import AVFoundation
import CoreML
import Foundation
import SwiftUI
import os

@main
struct BlackBearWatchApp: App {
    init() {
        WatchDiagnostics.log("app launch \(Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?")")
    }

    var body: some Scene {
        WindowGroup { WatchDictationView() }
    }
}

/// The microphone as 24 kHz mono 16-bit PCM, appended to the pending WAV as it is heard (WatchWAV.Writer). The
/// recogniser reads the samples back from that file, so nothing piles up in memory if recognition falls behind,
/// and a live dictation and a later retry of the same file see exactly the same samples. `start` returns how many
/// samples the file holds; the stream keeps only the latest count. Recording runs until `stop`, or stops itself at
/// two hours, when the watch runs short of storage, or when the file cannot be written.
private final class MicrophoneStream {
    enum Stop { case limit, storage, writeFailed }
    /// Storage left for everything else on the watch; a dictation stops before it would use it.
    static let reserveBytes = 25 << 20
    private let engine = AVAudioEngine()
    private let lock = NSLock()
    private let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(FlashWatchEngine.sampleRate),
                                       channels: 1, interleaved: false)!
    private var converter: AVAudioConverter?
    private var writer: WatchWAV.Writer?
    private var folder: URL?
    private var continuation: AsyncStream<Int>.Continuation?
    private var finished = false
    private var stopped: Stop?
    private var nextSpaceCheck = 0

    static func freeBytes(_ folder: URL) -> Int {
        (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]))?.volumeAvailableCapacity ?? Int.max
    }

    func start(writingTo url: URL, onStop: @escaping @Sendable (Stop) -> Void) throws -> AsyncStream<Int> {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0,
              let converter = AVAudioConverter(from: format, to: target) else { throw FlashError.recording }
        let writer = try WatchWAV.Writer(url: url, rate: FlashWatchEngine.sampleRate)
        let (stream, continuation) = AsyncStream<Int>.makeStream(bufferingPolicy: .bufferingNewest(1))
        lock.lock()
        self.converter = converter; self.writer = writer; self.continuation = continuation
        folder = url.deletingLastPathComponent()
        finished = false; stopped = nil; nextSpaceCheck = 0
        lock.unlock()
        input.installTap(onBus: 0, bufferSize: 4_096, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            self.lock.lock()
            let reason = self.convert(buffer)
            self.lock.unlock()
            if let reason { onStop(reason) }
        }
        do { engine.prepare(); try engine.start() }
        catch { stop(); throw error }
        return stream
    }

    /// Converts and appends to the file. Returns why recording has to stop, once. Call with the lock held.
    private func convert(_ buffer: AVAudioPCMBuffer?) -> Stop? {
        guard !finished, stopped == nil, let converter, let writer else { return nil }
        let ratio = target.sampleRate / converter.inputFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer?.frameLength ?? 0) * ratio) + 2_048
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return nil }
        var supplied = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, state in
            guard let buffer, !supplied else {
                state.pointee = buffer == nil ? .endOfStream : .noDataNow
                return nil
            }
            supplied = true
            state.pointee = .haveData
            return buffer
        }
        guard status != .error, let data = out.floatChannelData?[0] else { return nil }
        let count = min(Int(out.frameLength), FlashWatchEngine.maxSamples - writer.samples)
        if count > 0 {
            do { try writer.append(UnsafeBufferPointer(start: data, count: count)) }
            catch { stopped = .writeFailed; return stopped }
            continuation?.yield(writer.samples)
        }
        if writer.samples >= FlashWatchEngine.maxSamples { stopped = .limit; return stopped }
        if writer.samples >= nextSpaceCheck, let folder {
            nextSpaceCheck = writer.samples + 10 * FlashWatchEngine.sampleRate
            if Self.freeBytes(folder) < Self.reserveBytes { stopped = .storage; return stopped }
        }
        return nil
    }

    /// Stops the microphone, drains the resampler, closes the WAV (its header gets the final sizes) and ends the
    /// stream after a last count.
    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        lock.lock(); defer { lock.unlock() }
        guard !finished else { return }
        _ = convert(nil)
        finished = true
        if let writer {
            try? writer.close()
            continuation?.yield(writer.samples)
        }
        writer = nil
        converter = nil
        continuation?.finish()
        continuation = nil
    }
}

@MainActor
private final class WatchDictation: NSObject, ObservableObject {
    enum Phase { case idle, starting, recording, recognizing }
    /// The models load once, at launch, and stay loaded; dictation starts only when they are ready.
    enum ModelState: Equatable { case loading, ready, failed(String) }
    @Published private(set) var phase = Phase.idle
    @Published private(set) var began = Date()
    @Published private(set) var transcript = "" { didSet { shown = Self.shown(transcript) } }
    /// What the screen shows of `transcript`: the end of a long dictation (the whole text goes to iPhone).
    @Published private(set) var shown = ""
    static let shownCharacters = 1_200
    /// End of the running text of the dictation in progress (streaming recognition while recording).
    @Published private(set) var live = ""
    /// Seconds of recorded audio the recogniser has not reached yet.
    @Published private(set) var behind = 0.0
    /// Share of a saved recording recognised so far, during a retry.
    @Published private(set) var retryProgress: Double?
    @Published private(set) var error: String?
    @Published private(set) var pending = false
    @Published private(set) var noSpeech = false
    @Published private(set) var decoder = ""
    @Published private(set) var notice: String?
    @Published var confirmDiscard = false
    @Published private(set) var model = ModelState.loading
    /// Where the encoder runs and what loading cost (shown in Debug builds only).
    @Published private(set) var modelInfo = ""
    /// Debug builds on a physical watch: the latest line of the model probe (WatchProbe).
    @Published private(set) var probe = ""
    @Published var confirmClear = false
    private var microphone: MicrophoneStream?
    private var recognition: Task<Void, Never>?
    private var stopRequested = false
    private var dir: URL?
    private(set) var link: WatchLink?
    private let engine = FlashWatchEngine()
    private let session = AVAudioSession.sharedInstance()

    override init() {
        super.init()
        do {
            let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: true)
            var folder = base.appendingPathComponent("BlackBearWatch", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            var flags = URLResourceValues()
            flags.isExcludedFromBackup = true
            try folder.setResourceValues(flags)
            dir = folder
            if let draftURL = draftURL { transcript = (try? String(contentsOf: draftURL, encoding: .utf8)) ?? "" }
            if let decoderURL { decoder = (try? String(contentsOf: decoderURL, encoding: .utf8)) ?? "" }
            link = WatchLink(folder: folder)
            refreshPending()
            // A dictation cut short (the app was ended, the battery ran out) may declare a few seconds too few.
            if pending, let pendingURL { _ = try? WatchWAV.repair(pendingURL) }
        } catch { self.error = "無法準備 Apple Watch 的錄音空間。" }
        #if DEBUG && !targetEnvironment(simulator)
        // A requested probe loads the models its own way first; the app's own load follows it.
        if WatchProbe.start(pending: pendingURL, report: { [weak self] line in self?.probe = line },
                            done: { [weak self] in self?.loadModels() }) { return }
        #endif
        loadModels()
    }

    /// Loads the recogniser in the background; the first launch can take a while (see FlashWatchEngine.prepare).
    func loadModels() {
        guard FlashWatchEngine.hasModel else { model = .failed(FlashError.missingModel.localizedDescription); return }
        guard model != .ready else { return }
        model = .loading
        WatchDiagnostics.log("model load start")
        Task {
            do {
                let report = try await engine.prepare { line in WatchDiagnostics.log(line) }
                WatchDiagnostics.log("model ready: " + report.summary)
                modelInfo = report.summary
                model = .ready
            } catch {
                WatchDiagnostics.log("model load failed: \(error)")
                let reason = (error as? FlashError)?.localizedDescription ?? error.localizedDescription
                model = .failed("辨識模型載入失敗：\(reason)")
            }
        }
    }

    static func shown(_ text: String) -> String {
        text.count > shownCharacters ? "…" + String(text.suffix(shownCharacters)) : text
    }

    private var pendingURL: URL? { dir?.appendingPathComponent("pending.wav") }
    private var draftURL: URL? { dir?.appendingPathComponent("draft.txt") }
    private var decoderURL: URL? { dir?.appendingPathComponent("draft.decoder") }
    private func refreshPending() {
        pending = pendingURL.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
    }

    func start() async {
        guard phase == .idle, !pending, model == .ready else { return }
        guard let pendingURL else { error = "無法準備錄音空間。"; return }
        phase = .starting
        error = nil; noSpeech = false; notice = nil; live = ""; behind = 0; retryProgress = nil; stopRequested = false
        #if DEBUG && targetEnvironment(simulator)
        if let fixture = ProcessInfo.processInfo.environment["BLACKBEAR_WATCH_UI_FIXTURE"] {
            // UI and monkey tests: a prepared 24 kHz mono clip stands in for the microphone, streamed in real time.
            try? FileManager.default.removeItem(at: pendingURL)
            do { try FileManager.default.copyItem(at: URL(fileURLWithPath: fixture), to: pendingURL) }
            catch { phase = .idle; self.error = FlashError.recording.localizedDescription; return }
            began = Date(); phase = .recording
            recognition = Task { await recognize(fixtureSamples(pendingURL), file: pendingURL) }
            return
        }
        #endif
        guard let dir, MicrophoneStream.freeBytes(dir) > MicrophoneStream.reserveBytes + (3 << 20) else {
            phase = .idle; error = "Apple Watch 的儲存空間不足，請先清出一些空間再聽寫。"; return
        }
        guard await AVAudioApplication.requestRecordPermission() else {
            phase = .idle; error = FlashError.permission.localizedDescription; return
        }
        do {
            try session.setCategory(.record, mode: .measurement)
            try session.setActive(true)
            let microphone = MicrophoneStream()
            let available = try microphone.start(writingTo: pendingURL) { [weak self] reason in
                Task { @MainActor in self?.stopped(reason) }
            }
            self.microphone = microphone
            began = Date(); phase = .recording
            WatchDiagnostics.log("recording start")
            recognition = Task { await recognize(available, file: pendingURL) }
        } catch {
            microphone?.stop(); microphone = nil
            try? session.setActive(false)
            try? FileManager.default.removeItem(at: pendingURL)
            refreshPending()
            phase = .idle; self.error = FlashError.recording.localizedDescription
        }
    }

    /// Recognises the dictation while it is recorded, reading the samples back from the WAV as they arrive
    /// (`available` counts them); finishes when the recording stops. When the recogniser falls behind it catches up
    /// from the file, so the result is the same as for a retry of the whole recording.
    private func recognize(_ available: AsyncStream<Int>, file: URL) async {
        do {
            try await engine.begin()
            let reader = try WatchWAV.Reader(url: file)
            let rate = Double(FlashWatchEngine.sampleRate)
            var fed = 0, logged = 0
            for await total in available {
                while fed < total {
                    try Task.checkCancellation()
                    let samples = try reader.samples(from: fed, count: min(total - fed, 8 * FlashStreamPlan.chunk))
                    guard !samples.isEmpty else { break }
                    fed += samples.count
                    // The caption only once caught up: while behind, the steps matter more.
                    if let text = try await engine.append(samples, live: fed >= total), phase == .recording { live = text }
                    behind = Double(total - fed) / rate
                }
                if total - logged >= 60 * FlashWatchEngine.sampleRate {
                    logged = total
                    WatchDiagnostics.log(String(format: "recording %.0f s, behind %.1f s", Double(total) / rate, behind))
                }
            }
            guard stopRequested else { return }
            WatchDiagnostics.log(String(format: "recording stopped at %.1f s", Double(fed) / rate))
            let result = try await engine.finish()
            WatchDiagnostics.log("final text in \(result.millis) ms, \(result.text.count) characters")
            await completed(result)
        } catch {
            await engine.cancel()
            // Drain the rest so the microphone never waits on the stream.
            for await _ in available {}
            WatchDiagnostics.log("recognition failed: \(error)")
            if stopRequested { failed(error) }
        }
    }

    #if DEBUG && targetEnvironment(simulator)
    /// The fixture clip as if recorded: 640 ms more every 640 ms while "recording", the rest at once after stop.
    private func fixtureSamples(_ url: URL) -> AsyncStream<Int> {
        AsyncStream(bufferingPolicy: .bufferingNewest(1)) { continuation in
            Task { @MainActor in
                let total = (try? WatchWAV.Reader(url: url))?.layout.samples ?? 0
                var at = 0
                while at < total, phase == .recording {
                    at = min(total, at + FlashStreamPlan.chunk)
                    continuation.yield(at)
                    try? await Task.sleep(for: .milliseconds(640))
                }
                // A real recording only ends at stop.
                while phase == .recording { try? await Task.sleep(for: .milliseconds(200)) }
                continuation.yield(total)
                continuation.finish()
            }
        }
    }
    #endif

    /// The recording stopped itself; recognise what it holds.
    private func stopped(_ reason: MicrophoneStream.Stop) {
        guard phase == .recording else { return }
        switch reason {
        case .limit: notice = "已錄滿 2 小時，自動停止。"
        case .storage: notice = "Apple Watch 的儲存空間快滿了，已自動停止。"
        case .writeFailed: notice = "錄音檔無法繼續寫入，已停止並辨識停止前的內容。"
        }
        WatchDiagnostics.log("recording stopped itself: \(reason)")
        stop()
    }

    func stop() {
        guard phase == .recording else { return }
        stopRequested = true
        phase = .recognizing
        endMicrophone()
        if microphone == nil, recognition == nil { phase = .idle }
    }

    /// A call, Siri or another app took the microphone: keep what was recorded and recognise it.
    func interrupted() {
        guard phase == .recording else { return }
        notice = "錄音被打斷，已辨識到中斷為止的內容。"
        WatchDiagnostics.log("recording interrupted")
        stop()
    }

    private func endMicrophone() {
        microphone?.stop(); microphone = nil
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func completed(_ result: FlashTranscript) async {
        guard let pendingURL, let draftURL else { recognition = nil; phase = .idle; return }
        do {
            if !result.text.isEmpty {
                try result.text.write(to: draftURL, atomically: true, encoding: .utf8)
                if let decoderURL { try? result.decoder.write(to: decoderURL, atomically: true, encoding: .utf8) }
                transcript = result.text
                decoder = result.decoder
                await queueForPhone(result, audio: pendingURL)
            } else {
                noSpeech = true
                try FileManager.default.removeItem(at: pendingURL)
            }
        } catch {
            self.error = "辨識結果無法儲存。原錄音仍保留，可重試。"
        }
        live = ""; behind = 0; retryProgress = nil
        recognition = nil
        refreshPending()
        phase = .idle
    }

    private func failed(_ error: Error) {
        recognition = nil
        live = ""; behind = 0; retryProgress = nil
        if (error as? FlashError) == .emptyAudio, let pendingURL {
            try? FileManager.default.removeItem(at: pendingURL)
        }
        self.error = (error as? FlashError)?.localizedDescription ?? "離線辨識失敗。原錄音仍保留，可重試。"
        refreshPending()
        phase = .idle
    }

    func retry() {
        guard phase == .idle, pending, model == .ready, let pendingURL else { return }
        phase = .recognizing; error = nil; noSpeech = false; notice = nil; stopRequested = true; retryProgress = 0
        recognition = Task {
            do {
                let result = try await engine.transcribe(pendingURL) { share in
                    Task { @MainActor [weak self] in if self?.phase == .recognizing { self?.retryProgress = share } }
                }
                await completed(result)
            } catch { failed(error) }
        }
    }

    /// Hand the recording to the iPhone outbox; it is deleted there only after the phone confirms it saved it.
    private func queueForPhone(_ result: FlashTranscript, audio: URL) async {
        guard let link, !link.isFull else {
            try? FileManager.default.removeItem(at: audio)
            if link != nil { notice = "iPhone 佇列已滿，這段只保存在錶上。" }
            return
        }
        do { try await link.enqueue(audio: audio, transcript: result) }
        catch {
            try? FileManager.default.removeItem(at: audio)
            notice = "無法排入 iPhone 佇列。逐字稿已保存在錶上。"
        }
    }

    func discardPending() {
        guard phase == .idle, pending, let pendingURL else { return }
        do { try FileManager.default.removeItem(at: pendingURL); error = nil }
        catch { self.error = "無法刪除這段錄音。" }
        refreshPending()
    }

    func clearDraft() {
        guard phase == .idle, let draftURL else { return }
        do {
            try FileManager.default.removeItem(at: draftURL)
            if let decoderURL { try? FileManager.default.removeItem(at: decoderURL) }
            transcript = ""; decoder = ""; noSpeech = false; notice = nil
        }
        catch { self.error = "無法清除逐字稿。" }
    }
}

private struct WatchDictationView: View {
    @StateObject private var dictation = WatchDictation()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            Group {
                switch dictation.phase {
                case .recording, .recognizing: liveScreen
                case .idle, .starting: idleScreen
                }
            }
            .navigationTitle(title)
        }
        .modifier(DictationFeedback(phase: dictation.phase, transcript: dictation.transcript, error: dictation.error))
        .onChange(of: scenePhase) { _, phase in
            WatchDiagnostics.log("scene \(phase)")
            if phase == .active { dictation.link?.sendPending() }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { note in
            if note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.began.rawValue {
                dictation.interrupted()
            }
        }
        .confirmationDialog("刪除待辨識錄音？", isPresented: $dictation.confirmDiscard, titleVisibility: .visible) {
            Button("刪除錄音", role: .destructive) { dictation.discardPending() }
        }
        .confirmationDialog("清除最近一次逐字稿？", isPresented: $dictation.confirmClear, titleVisibility: .visible) {
            Button("清除逐字稿", role: .destructive) { dictation.clearDraft() }
        }
    }

    private var title: String {
        switch dictation.phase {
        case .recording: "錄音中"
        case .recognizing: "辨識中"
        case .idle, .starting: "黑熊聽寫"
        }
    }

    /// While recording and finishing, nothing scrolls: the caption takes the top of the screen and keeps its newest
    /// words in view (older lines leave at the top), with the time and the stop button fixed below it.
    private var liveScreen: some View {
        VStack(alignment: .leading, spacing: 6) {
            LiveCaption(text: dictation.live,
                        placeholder: dictation.phase == .recording ? "開始說話，字會出現在這裡。" : "")
            if let text = dictation.error {
                Text(text).font(.caption2).foregroundStyle(.orange).lineLimit(2)
            }
            liveStatus
        }
        .padding(.horizontal, 3)
    }

    @ViewBuilder private var liveStatus: some View {
        if dictation.phase == .recording {
            TimelineView(.periodic(from: dictation.began, by: 1)) { context in
                let elapsed = Self.clock(context.date.timeIntervalSince(dictation.began))
                let late = dictation.behind >= 5
                HStack(spacing: 5) {
                    Circle().fill(.red).frame(width: 7, height: 7)
                    Text(elapsed).font(.footnote.monospacedDigit()).foregroundStyle(.red)
                    Spacer(minLength: 4)
                    if late {
                        Label("落後 " + Self.clock(dictation.behind), systemImage: "hourglass")
                            .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("錄音中 " + elapsed + (late ? "，辨識落後一點，停止後會補完" : ""))
                .accessibilityIdentifier("watch.elapsed")
            }
            Button { dictation.stop() } label: {
                Label("停止並辨識", systemImage: "stop.fill")
            }.buttonStyle(.borderedProminent).tint(.red).accessibilityIdentifier("watch.stop")
        } else if let share = dictation.retryProgress {
            ProgressView(value: share) { Text("正在辨識保留的錄音").font(.caption) }
        } else {
            ProgressView("正在完成辨識")
            if dictation.behind >= 2 {
                Text("還有約 \(Self.clock(dictation.behind)) 的錄音待辨識").font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private var idleScreen: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                // The button first: on a 41 mm screen a heading above it pushed the result below the fold.
                action
                if let text = dictation.error {
                    Text(text).font(.footnote).foregroundStyle(.orange)
                }
                if dictation.noSpeech {
                    Text("沒有聽到說話，請再試一次。").font(.footnote).foregroundStyle(.secondary)
                        .accessibilityIdentifier("watch.noSpeech")
                }
                if let notice = dictation.notice {
                    Text(notice).font(.footnote).foregroundStyle(.orange)
                }
                if !dictation.transcript.isEmpty {
                    // The decoder is for tests only (watch.decoder.ctc+3gram proves the LM ran), never shown or spoken.
                    Text("最近一次聽寫")
                        .font(.caption).foregroundStyle(.secondary)
                        .accessibilityIdentifier("watch.decoder." + (dictation.decoder.isEmpty ? "none" : dictation.decoder))
                    Text(dictation.shown).font(.body)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .accessibilityIdentifier("watch.transcript")
                    if dictation.shown.count < dictation.transcript.count {
                        Text("這裡只顯示最後一段；完整逐字稿會傳到 iPhone。").font(.caption2).foregroundStyle(.secondary)
                    }
                    if dictation.phase == .idle {
                        Button("清除逐字稿", role: .destructive) { dictation.confirmClear = true }
                            .font(.footnote).buttonStyle(.plain)
                            .accessibilityIdentifier("watch.clear")
                    }
                }
                if let link = dictation.link { PhoneDeliveryStatus(link: link) }
                #if DEBUG
                if !dictation.modelInfo.isEmpty {
                    Text("模型：" + dictation.modelInfo).font(.caption2).foregroundStyle(.secondary)
                }
                if !dictation.probe.isEmpty {
                    Text("診斷：" + dictation.probe).font(.caption2).foregroundStyle(.secondary)
                }
                #endif
            }.padding(.horizontal, 3)
        }
    }

    /// Elapsed time as m:ss, or h:mm:ss from an hour on.
    static func clock(_ seconds: TimeInterval) -> String {
        let t = max(0, Int(seconds))
        return t >= 3_600 ? String(format: "%d:%02d:%02d", t / 3_600, t / 60 % 60, t % 60)
                          : String(format: "%d:%02d", t / 60, t % 60)
    }

    @ViewBuilder private var action: some View {
        switch dictation.phase {
        case .starting: ProgressView("準備麥克風")
        case .recording, .recognizing: EmptyView()  // liveScreen
        case .idle:
            switch dictation.model {
            case .loading:
                ProgressView("正在準備模型").accessibilityIdentifier("watch.loading")
                Text("第一次開啟需要比較久，請讓螢幕保持亮著。").font(.caption).foregroundStyle(.secondary)
            case .failed(let reason):
                Text(reason).font(.footnote).foregroundStyle(.orange)
                if FlashWatchEngine.hasModel {
                    Button("重新載入模型") { dictation.loadModels() }.buttonStyle(.borderedProminent)
                        .accessibilityIdentifier("watch.reload")
                }
            case .ready:
                if dictation.pending {
                    Button("重試離線辨識") { dictation.retry() }.buttonStyle(.borderedProminent)
                        .accessibilityIdentifier("watch.retry")
                } else {
                    Button { Task { await dictation.start() } } label: {
                        Label("開始聽寫", systemImage: "mic.fill")
                    }.buttonStyle(.borderedProminent).tint(.green).accessibilityIdentifier("watch.start")
                    if dictation.transcript.isEmpty {
                        Text("按下開始後會一直錄到你按停止，放下手腕也繼續錄。在錶上離線辨識，邊說邊出字。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            if dictation.pending {
                if dictation.model != .ready {
                    Text("待辨識的錄音已保留，模型準備好後可以重試。").font(.caption).foregroundStyle(.secondary)
                }
                Button("刪除待辨識錄音", role: .destructive) { dictation.confirmDiscard = true }
                    .accessibilityIdentifier("watch.discard")
            }
        }
    }
}

/// A live caption that keeps its newest words on screen. It starts at the top; once the words no longer fit,
/// older lines leave at the top behind a short fade, instead of new words running off the bottom.
private struct LiveCaption: View {
    let text: String
    let placeholder: String
    @State private var height: CGFloat = 0
    @State private var room: CGFloat = 0

    var body: some View {
        if text.isEmpty {
            Text(placeholder).font(.footnote).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        } else {
            let overflow = height > room + 0.5
            TailLayout {
                Text(text).font(.body)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
                    .accessibilityIdentifier("watch.live")
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { room = $0 }
            .clipped()
            .mask {
                VStack(spacing: 0) {
                    // The cut-off line at the top is hidden, the one under it fades in.
                    LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .clear, location: 0.35),
                                           .init(color: .black, location: 1)], startPoint: .top, endPoint: .bottom)
                        .frame(height: overflow ? 30 : 0)
                    Rectangle()
                }
            }
        }
    }
}

/// Places its one view at the top while it fits, and bottom-aligned (overflowing upward) once it does not.
/// Text is measured at its full height, so it is never cut short with an ellipsis at the end.
struct TailLayout: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let view = subviews.first else { return .zero }
        let width = proposal.width ?? view.sizeThatFits(.unspecified).width
        let natural = view.sizeThatFits(ProposedViewSize(width: width, height: nil)).height
        return CGSize(width: width, height: proposal.height.map { min($0, natural) } ?? natural)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let view = subviews.first else { return }
        let natural = view.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil)).height
        let y = natural > bounds.height ? bounds.maxY - natural : bounds.minY
        view.place(at: CGPoint(x: bounds.minX, y: y), anchor: .topLeading,
                   proposal: ProposedViewSize(width: bounds.width, height: natural))
    }
}

/// Felt, not looked at: the wrist is often down while dictating.
private struct DictationFeedback: ViewModifier {
    let phase: WatchDictation.Phase
    let transcript: String
    let error: String?

    func body(content: Content) -> some View {
        content
            .sensoryFeedback(.start, trigger: phase) { (_: WatchDictation.Phase, new: WatchDictation.Phase) in new == .recording }
            .sensoryFeedback(.stop, trigger: phase) { (old: WatchDictation.Phase, _: WatchDictation.Phase) in old == .recording }
            .sensoryFeedback(.success, trigger: transcript) { (old: String, new: String) in !new.isEmpty && new != old }
            .sensoryFeedback(.error, trigger: error) { (_: String?, new: String?) in new != nil }
    }
}

/// Where the latest dictations are on their way to iPhone.
private struct PhoneDeliveryStatus: View {
    @ObservedObject var link: WatchLink

    var body: some View {
        Group {
            switch link.delivery {
            case .noPhoneApp:
                Label("iPhone 尚未安裝黑熊聽寫，\(link.queued) 段等待傳送", systemImage: "iphone.slash")
            case .failed:
                VStack(alignment: .leading, spacing: 4) {
                    Label("傳到 iPhone 失敗，\(link.queued) 段保留在錶上", systemImage: "exclamationmark.triangle")
                    Button("重新傳送") { link.sendPending() }.accessibilityIdentifier("watch.resend")
                }
            case .sending where link.queued > 0:
                Label("正在傳到 iPhone（\(link.queued) 段）", systemImage: "arrow.up.circle")
            case .saved:
                Label("已存到 iPhone，可用完整版 BlackBear 修正", systemImage: "checkmark.circle")
            default:
                if link.queued > 0 {
                    Label("\(link.queued) 段等待傳到 iPhone", systemImage: "clock")
                }
            }
        }
        .font(.caption2).foregroundStyle(.secondary)
        .accessibilityIdentifier("watch.link")
    }
}

/// Debug builds: one line per event in Documents/diagnostics.log (model loading, where the encoder runs, timings).
/// Read it from the Mac with `xcrun devicectl device copy from --device <watch> --domain-type appDataContainer
/// --domain-identifier com.example.blackbearlocal.watchkitapp --source Documents/diagnostics.log --destination .`.
/// Release builds write nothing.
enum WatchDiagnostics {
    static func log(_ line: String) {
        #if DEBUG
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let url = docs.appendingPathComponent("diagnostics.log")
        let text = "\(ISO8601DateFormatter().string(from: Date())) \(line)\n"
        FileHandle.standardError.write(Data(("BlackBearWatch: " + text).utf8))
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile(); handle.write(Data(text.utf8)); try? handle.close()
        } else {
            try? Data(text.utf8).write(to: url)
        }
        #endif
    }
}

#if DEBUG && !targetEnvironment(simulator)
/// Physical-watch diagnostics (Debug builds only): loads the encoder on the CPU and then on the Neural Engine and
/// times both. Runs only when Documents/probe.request exists (copy one in with devicectl), before the app's own
/// model load; appends to Documents/probe.log.
enum WatchProbe {
    /// Returns true when a probe was requested and started; `done` runs after it.
    static func start(pending: URL?, report: @escaping @MainActor (String) -> Void,
                      done: @escaping @MainActor () -> Void) -> Bool {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return false }
        let request = docs.appendingPathComponent("probe.request"), log = docs.appendingPathComponent("probe.log")
        guard fm.fileExists(atPath: request.path) else { return false }
        try? fm.removeItem(at: request)
        // A copy: the dictation UI may retry or delete the pending recording meanwhile.
        var clip: URL?
        if let pending, fm.fileExists(atPath: pending.path) {
            let copy = fm.temporaryDirectory.appendingPathComponent("probe-pending.wav")
            try? fm.removeItem(at: copy)
            if (try? fm.copyItem(at: pending, to: copy)) != nil { clip = copy }
        }
        Task.detached(priority: .userInitiated) {
            await run(log: log, pending: clip, report: report)
            await done()
        }
        return true
    }

    private static func run(log: URL, pending: URL?, report: @escaping @MainActor (String) -> Void) async {
        let origin = Date()
        func write(_ line: String) async {
            let text = String(format: "%@ +%.1fs %@\n", ISO8601DateFormatter().string(from: Date()),
                              Date().timeIntervalSince(origin), line)
            if let handle = try? FileHandle(forWritingTo: log) {
                handle.seekToEndOfFile(); handle.write(Data(text.utf8)); try? handle.close()
            } else {
                try? Data(text.utf8).write(to: log)
            }
            await report(line)
        }
        func memory() -> String { String(format: "%.0f MB free", Double(os_proc_available_memory()) / 1_048_576) }
        func millis(_ t: Date) -> Int { Int(Date().timeIntervalSince(t) * 1000) }

        await write("probe start: \(ProcessInfo.processInfo.operatingSystemVersionString), " +
                    "RAM \(ProcessInfo.processInfo.physicalMemory / 1_048_576) MB, \(memory())")
        // 10.24 s of a quiet synthetic signal (the first release's dictation limit), 17 steps.
        let synthetic = FileManager.default.temporaryDirectory.appendingPathComponent("probe-10s.wav")
        do {
            let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(FlashWatchEngine.sampleRate),
                                       channels: 1, interleaved: false)!
            let n = 245_760   // 10.24 s, the probe's fixed clip
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n))!
            buffer.frameLength = AVAudioFrameCount(n)
            var seed: UInt32 = 1
            for i in 0..<n {
                seed = seed &* 1_664_525 &+ 1_013_904_223
                let noise = Float(seed >> 8) / Float(1 << 24) - 0.5
                buffer.floatChannelData![0][i] = 0.05 * sin(Float(i) * 0.03) * (1 + sin(Float(i) * 0.0004)) + 0.01 * noise
            }
            try? FileManager.default.removeItem(at: synthetic)
            let file = try AVAudioFile(forWriting: synthetic, settings: format.settings,
                                       commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        } catch {
            await write("synthetic clip failed: \(error)")
            return
        }
        defer { try? FileManager.default.removeItem(at: synthetic) }
        var clips = [("10.24 s synthetic", synthetic)]
        if let pending { clips.append(("pending recording", pending)) }
        clips.append(("10.24 s synthetic again", synthetic))

        for (name, units) in [("CPU", MLComputeUnits.cpuOnly), ("ANE", MLComputeUnits.cpuAndNeuralEngine)] {
            let engine = FlashWatchEngine(encoderUnits: units)
            await write("\(name): loading models, \(memory())")
            let ticker = Task {
                var waited = 0
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(10))
                    waited += 10
                    if !Task.isCancelled { await write("\(name): still loading after \(waited) s, \(memory())") }
                }
            }
            var started = Date()
            do { try await engine.prepare() } catch {
                ticker.cancel()
                await write("\(name): load failed after \(millis(started)) ms: \(error)")
                continue
            }
            ticker.cancel()
            await write("\(name): loaded in \(millis(started)) ms, \(memory())")
            for (label, url) in clips {
                do {
                    let result = try await engine.transcribe(url)
                    let steps = FlashStreamPlan.steps(FlashStreamPlan.usable(Int(result.duration * Double(FlashWatchEngine.sampleRate))))
                    await write("\(name): \(label) \(String(format: "%.2f", result.duration)) s -> \(result.millis) ms, " +
                                "\(steps) steps, \(result.millis / max(1, steps)) ms/step, \(memory()): \(result.text)")
                } catch {
                    await write("\(name): \(label) failed: \(error)")
                }
            }
            await engine.unload()
            started = Date()
            let again = FlashWatchEngine(encoderUnits: units)
            do { try await again.prepare(); await write("\(name): second load \(millis(started)) ms") }
            catch { await write("\(name): second load failed: \(error)") }
            await again.unload()
        }

        if let url = Bundle.main.url(forResource: "FlashWatch", withExtension: "mlmodelc") {
            let started = Date()
            do {
                let config = MLModelConfiguration()
                config.computeUnits = .cpuAndNeuralEngine
                let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
                guard case let .program(program) = plan.modelStructure, let main = program.functions["main"] else {
                    await write("compute plan: not a program"); return
                }
                var count: [String: Int] = [:], cost: [String: Double] = [:], off: [String: Int] = [:]
                func visit(_ block: MLModelStructure.Program.Block) {
                    for op in block.operations {
                        for inner in op.blocks { visit(inner) }
                        if op.operatorName == "const" { continue }
                        let device: String
                        switch plan.deviceUsage(for: op)?.preferred {
                        case .some(.cpu): device = "CPU"
                        case .some(.gpu): device = "GPU"
                        case .some(.neuralEngine): device = "ANE"
                        default: device = "?"
                        }
                        count[device, default: 0] += 1
                        cost[device, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
                        if device != "ANE" { off[op.operatorName, default: 0] += 1 }
                    }
                }
                visit(main.block)
                let summary = count.keys.sorted().map { String(format: "%@ %d ops %.1f%%", $0, count[$0]!, cost[$0]! * 100) }
                await write("compute plan (\(millis(started)) ms): " + summary.joined(separator: ", ") +
                            "; off ANE: " + off.sorted { $0.key < $1.key }.map { "\($0.key)x\($0.value)" }.joined(separator: " "))
            } catch {
                await write("compute plan failed: \(error)")
            }
        }
        await write("probe done")
    }
}
#endif
