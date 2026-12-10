import AVFoundation
import Foundation
import os

@MainActor
final class LiveCapture {
    private let engine = AVAudioEngine()
    private var sink: Sink?
    private var installed = false
    var duration: Double { sink?.seconds ?? 0 }
    var isRunning: Bool { installed && engine.isRunning }
    func snapshot(from start: Double,to end: Double) -> ([Float],Double)? { sink?.snapshot(from:start,to:end) }

    private final class Sink {
        private let guardLock = NSLock()
        private let file: AVAudioFile
        private var frames: AVAudioFramePosition = 0
        private var failed = false
        private var ring: [Float]
        init(file: AVAudioFile) {
            self.file = file
            ring = Array(repeating:0,count:Int(13.0*file.processingFormat.sampleRate))
        }
        func snapshot(from start: Double,to end: Double) -> ([Float],Double)? {
            guardLock.lock(); defer { guardLock.unlock() }
            guard !ring.isEmpty else { return nil }
            let rate = file.processingFormat.sampleRate
            let lo = Int((start*rate).rounded()), hi = min(Int(frames),Int((end*rate).rounded()))
            guard hi>lo && lo >= max(0,Int(frames)-ring.count) else { return nil }
            return ((lo..<hi).map { ring[$0 % ring.count] },rate)
        }
        var seconds: Double {
            guardLock.lock(); defer { guardLock.unlock() }
            return Double(frames) / file.processingFormat.sampleRate
        }
        func append(_ buffer: AVAudioPCMBuffer) -> Error? {
            guardLock.lock(); defer { guardLock.unlock() }
            guard !failed else { return nil }
            do {
                try file.write(from: buffer)
                if !ring.isEmpty, let channels = buffer.floatChannelData {
                    let channelCount = Int(buffer.format.channelCount)
                    let inputStride = buffer.stride
                    for x in 0..<Int(buffer.frameLength) {
                        var z: Float = 0
                        for c in 0..<channelCount {
                            z += buffer.format.isInterleaved ? channels[0][x*inputStride+c] : channels[c][x*inputStride]
                        }
                        ring[(Int(frames)+x) % ring.count] = z/Float(channelCount)
                    }
                }
                frames += AVAudioFramePosition(buffer.frameLength)
                return nil
            } catch {
                failed = true
                return error
            }
        }
    }

    func start(url: URL,onWriteError: @escaping (Error) -> Void) throws {
        let node = engine.inputNode
        let format = node.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0, format.commonFormat == .pcmFormatFloat32
        else { throw LocalAudioError.unreadable }
        let file = try AVAudioFile(forWriting: url, settings: format.settings,
                                   commonFormat: format.commonFormat, interleaved: format.isInterleaved)
        // The open file remains writable at lock; after it closes, the file is protected while locked.
        #if os(iOS) && !targetEnvironment(simulator)
        try FileManager.default.setAttributes([.protectionKey: FileProtectionType.completeUnlessOpen], ofItemAtPath: url.path)
        #endif
        let sink = Sink(file:file)
        self.sink = sink
        node.installTap(onBus: 0, bufferSize: 4096, format: format) { buffer, _ in
            if let error = sink.append(buffer) { Task { @MainActor in onWriteError(error) } }
        }
        installed = true
        do { engine.prepare(); try engine.start() }
        catch { stop(); throw error }
    }

    func stop() {
        if installed {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            installed = false
        }
        sink = nil
    }
}

/// AVFoundation writes the original movie while the same session supplies local PCM to BlackBear.
final class CameraMovieCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate,
    AVCaptureFileOutputRecordingDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    /// Connected while the session is configured, before it runs. Attaching a preview to a running
    /// session rebuilds the capture graph, and that ends the movie a fraction of a second after it starts.
    /// The capture owns it, so hiding and showing the camera view never changes the graph either.
    let previewLayer = AVCaptureVideoPreviewLayer()
    private let queue = DispatchQueue(label: "blackbear.camera.capture", qos: .userInitiated)
    private let audioQueue = DispatchQueue(label: "blackbear.camera.pcm", qos: .userInitiated)
    private let movie = AVCaptureMovieFileOutput()
    private let audio = AVCaptureAudioDataOutput()
    private let pcm = CameraPCMHistory()
    private var finish: (@MainActor (Error?) -> Void)?
    private var starting: CheckedContinuation<Void, Error>?
    private let logger = Logger(subsystem: "com.example.blackbearlocal", category: "CameraCapture")
    private(set) var hasLivePCM = false
    private var cachedFormat: AVAudioFormat?
    private var cachedPCM: AVAudioPCMBuffer?
    var audioDuration: Double { pcm.duration }
    var duration: Double {
        let recorded = movie.recordedDuration.seconds
        return recorded.isFinite ? max(recorded, audioDuration) : audioDuration
    }
    func snapshot(from start: Double, to end: Double) -> ([Float], Double)? { pcm.snapshot(from: start, to: end) }

    func start(url: URL, angle: CGFloat, position: AVCaptureDevice.Position,
               requiredInput: String? = nil,
               didFinish: @escaping @MainActor (Error?) -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    try self.configure(angle: angle, position: position)
                    self.session.startRunning()
                    // Preview is optional. A rejected combined graph must not prevent
                    // the primary movie (including its original audio) from recording.
                    if self.session.outputs.contains(self.audio),
                       (!self.session.isRunning ||
                        self.movie.connection(with: .video)?.isActive != true ||
                        self.movie.connection(with: .audio)?.isActive != true) {
                        self.logger.notice("Retrying camera without the caption output")
                        self.teardown()
                        self.session.beginConfiguration()
                        self.session.removeOutput(self.audio)
                        self.session.commitConfiguration()
                        self.session.startRunning()
                    }
                    guard self.session.isRunning, self.movie.connection(with: .video)?.isActive == true else {
                        throw CameraCaptureError.unavailable
                    }
                    guard self.movie.connection(with: .audio)?.isActive == true else {
                        throw CameraCaptureError.microphoneUnavailable
                    }
                    self.hasLivePCM = self.audio.connection(with: .audio)?.isActive == true
                    #if os(iOS)
                    let currentInput = AVAudioSession.sharedInstance().currentRoute.inputs.first
                    guard let currentInput, requiredInput == nil || currentInput.uid == requiredInput
                    else { throw CameraCaptureError.microphoneUnavailable }
                    #endif
                    self.finish = didFinish
                    self.starting = continuation
                    self.movie.startRecording(to: url, recordingDelegate: self)
                    self.queue.asyncAfter(deadline: .now() + 8) {
                        guard let start = self.starting else { return }
                        self.starting = nil
                        self.finish = nil
                        self.logger.error("Camera recording did not acknowledge start")
                        self.movie.stopRecording()
                        self.teardown()
                        start.resume(throwing: CameraCaptureError.startTimedOut)
                    }
                } catch {
                    let failure = error as NSError
                    self.logger.error("Camera setup failed (\(failure.domain, privacy: .public): \(failure.code))")
                    self.teardown()
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func stop() {
        queue.async {
            self.logger.notice("Stop requested after \(self.movie.recordedDuration.seconds, privacy: .public) s")
            self.movie.stopRecording()
        }
    }

    private func teardown() {
        audio.setSampleBufferDelegate(nil, queue: nil)
        if session.isRunning { session.stopRunning() }
    }

    private func configure(angle: CGFloat, position: AVCaptureDevice.Position) throws {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
              let microphone = AVCaptureDevice.default(for: .audio) else { throw CameraCaptureError.unavailable }
        let cameraInput = try AVCaptureDeviceInput(device: camera)
        let microphoneInput = try AVCaptureDeviceInput(device: microphone)
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        #if os(iOS)
        session.usesApplicationAudioSession = true
        session.automaticallyConfiguresApplicationAudioSession = false
        #endif
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard session.canAddInput(cameraInput) else { throw CameraCaptureError.unavailable }
        session.addInput(cameraInput)
        guard session.canAddInput(microphoneInput) else { throw CameraCaptureError.unavailable }
        session.addInput(microphoneInput)
        // The layer is not on screen yet, so it can be set up on this queue.
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        previewLayer.videoGravity = .resizeAspect
        previewLayer.session = session
        CATransaction.commit()
        guard session.canAddOutput(movie) else { throw CameraCaptureError.unavailable }
        session.addOutput(movie)
        movie.minFreeDiskSpaceLimit = 200 * 1024 * 1024
        // The supported deployment targets permit concurrent movie and audio sample
        // outputs, but availability depends on the actual capture graph.
        if session.canAddOutput(audio) {
            session.addOutput(audio)
            audio.setSampleBufferDelegate(self, queue: audioQueue)
        }
        if let connection = movie.connection(with: .video), connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
        }
        if let connection = previewLayer.connection, connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard movie.isRecording, let desc = CMSampleBufferGetFormatDescription(sampleBuffer) else { return }
        let count = CMSampleBufferGetNumSamples(sampleBuffer)
        guard count > 0, count <= 16_384 else { return }
        if cachedFormat?.formatDescription != desc {
            cachedFormat = AVAudioFormat(cmAudioFormatDescription: desc)
            cachedPCM = nil
        }
        guard let format = cachedFormat, format.sampleRate > 0 else { return }
        if cachedPCM == nil || (cachedPCM?.frameCapacity ?? 0) < AVAudioFrameCount(count) {
            cachedPCM = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))
        }
        guard let buffer = cachedPCM else { return }
        buffer.frameLength = AVAudioFrameCount(count)
        guard CMSampleBufferCopyPCMDataIntoAudioBufferList(sampleBuffer, at: 0, frameCount: Int32(count),
                                                          into: buffer.mutableAudioBufferList) == noErr else { return }
        pcm.append(buffer)
    }

    func fileOutput(_ output: AVCaptureFileOutput, didStartRecordingTo fileURL: URL,
                    from connections: [AVCaptureConnection]) {
        queue.async {
            guard let start = self.starting else { return }
            self.starting = nil
            start.resume()
        }
    }

    func fileOutput(_ output: AVCaptureFileOutput, didFinishRecordingTo outputFileURL: URL,
                    from connections: [AVCaptureConnection], error: Error?) {
        queue.async {
            let seconds = output.recordedDuration.seconds
            self.teardown()
            if let failure = error as NSError? {
                self.logger.error("Movie output ended after \(seconds, privacy: .public) s (\(failure.domain, privacy: .public): \(failure.code))")
            } else {
                self.logger.notice("Movie output finished after \(seconds, privacy: .public) s")
            }
            let finish = self.finish
            self.finish = nil
            if let start = self.starting {
                self.starting = nil
                start.resume(throwing: CameraStartupIssue(cause: error))
            } else {
                Task { @MainActor in finish?(error) }
            }
        }
    }
}

enum CameraInputChange: Equatable {
    case wait, keepRecording, finishRecording

    static func resolve(required: String?, actual: String?) -> Self {
        if let required { return actual == required ? .keepRecording : .finishRecording }
        return actual == nil ? .wait : .keepRecording
    }
}

private struct CameraStartupIssue: LocalizedError {
    let cause: Error?
    var errorDescription: String? {
        (CameraCaptureError.startFailure(cause).errorDescription ?? "錄影無法開始。") +
            CameraCaptureError.diagnostic(cause)
    }
}

enum CameraCaptureError: LocalizedError {
    case denied, unavailable, microphoneUnavailable, startTimedOut, startFailed, cameraBusy, diskFull, incomplete
    static func startFailure(_ error: Error?) -> CameraCaptureError {
        guard let failure = error as NSError?, failure.domain == AVFoundationErrorDomain else { return .startFailed }
        switch AVError.Code(rawValue: failure.code) {
        case .diskFull: return .diskFull
        case .deviceAlreadyUsedByAnotherSession, .deviceInUseByAnotherApplication: return .cameraBusy
        default: return .startFailed
        }
    }
    static func diagnostic(_ error: Error?) -> String {
        guard let failure = error as NSError? else { return "" }
        // Only permit numeric codes, never system paths, device names or media content.
        let system = failure.domain == AVFoundationErrorDomain ? "相機" : "系統"
        return "（\(system)代碼 \(failure.code)）"
    }

    static func finishMessage(_ error: Error?, usableVideo: Bool, hasAudio: Bool) -> String {
        let code = (error as NSError?).flatMap { $0.domain == AVFoundationErrorDomain ? $0.code : nil }
        let detail: String
        switch code {
        case AVError.Code.diskFull.rawValue: detail = "儲存空間不足，錄影已結束。"
        // AVErrorSessionWasInterrupted and AVErrorMediaServicesWereReset
        // are not exposed by the macOS Swift overlay used by logic tests.
        case -11818, -11819, AVError.Code.sessionNotRunning.rawValue:
            detail = "系統中斷了相機。回到黑熊聽寫後可以再試一次。"
        case AVError.Code.deviceWasDisconnected.rawValue, AVError.Code.deviceNotConnected.rawValue:
            detail = "相機或麥克風已斷線，錄影已結束。"
        default:
            detail = usableVideo && !hasAudio ? "影片沒有收到麥克風聲音。" : "錄影沒有正常完成。"
        }
        let saved = usableVideo ? "已將可播放的片段保留在錄音庫。" : ""
        return detail + saved + diagnostic(error)
    }

    static func movieWasSaved(_ error: Error?) -> Bool {
        guard let failure = error as NSError? else { return true }
        return failure.domain == AVFoundationErrorDomain &&
            (failure.userInfo[AVErrorRecordingSuccessfullyFinishedKey] as? Bool) == true
    }
    var errorDescription: String? {
        switch self {
        case .denied: return "請在設定允許黑熊聽寫使用相機，才能錄影。"
        case .unavailable: return "這台裝置目前無法啟動相機。你仍可使用錄音加字幕。"
        case .microphoneUnavailable: return "相機目前無法使用麥克風。請重新連接麥克風，或改選「系統自動」後再試。"
        case .startTimedOut: return "相機沒有確認開始錄影。請關閉其他正在使用相機的 App 後再試。"
        case .startFailed: return "相機沒有開始錄影。請切換前後鏡頭，或將麥克風改為「系統自動」後再試。"
        case .cameraBusy: return "相機正由其他 App 使用。請關閉該 App 後再試。"
        case .diskFull: return "裝置空間不足。請清出一些空間再開始錄影。"
        case .incomplete: return "錄影沒有正常完成。若有可用片段，已保留在錄音庫。"
        }
    }
}

final class CameraPCMHistory {
    private let lock = NSLock()
    private var rate = 0.0
    private var frames = 0
    private var ring: [Float] = []
    var duration: Double {
        lock.lock(); defer { lock.unlock() }
        return rate > 0 ? Double(frames) / rate : 0
    }

    func snapshot(from start: Double, to end: Double) -> ([Float], Double)? {
        lock.lock(); defer { lock.unlock() }
        guard !ring.isEmpty, rate > 0 else { return nil }
        let lo = Int((start * rate).rounded())
        let hi = min(frames, Int((end * rate).rounded()))
        guard hi > lo, lo >= max(0, frames - ring.count) else { return nil }
        return ((lo..<hi).map { ring[$0 % ring.count] }, rate)
    }

    func append(_ buffer: AVAudioPCMBuffer) {
        lock.lock(); defer { lock.unlock() }
        let value = buffer.format.sampleRate
        guard value.isFinite, value > 0, rate == 0 || rate == value else { return }
        let channels = Int(buffer.format.channelCount), stride = buffer.stride
        guard channels > 0 else { return }
        let count = Int(buffer.frameLength), interleaved = buffer.format.isInterleaved
        func store(_ sample: (Int, Int) -> Float) {
            if ring.isEmpty { rate = value; ring = Array(repeating: 0, count: Int(value * 13)) }
            for frame in 0..<count {
                var sum: Float = 0
                for channel in 0..<channels {
                    let offset = frame * stride + (interleaved ? channel : 0)
                    sum += sample(interleaved ? 0 : channel, offset)
                }
                ring[(frames + frame) % ring.count] = sum / Float(channels)
            }
            frames += count
        }
        if let data = buffer.floatChannelData { store { data[$0][$1] } }
        else if let data = buffer.int16ChannelData { store { Float(data[$0][$1]) / 32768 } }
        else if let data = buffer.int32ChannelData { store { Float(data[$0][$1]) / 2147483648 } }
    }
}
