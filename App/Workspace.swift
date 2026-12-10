import Foundation
import AVFoundation
import UIKit
#if canImport(MLX)
import CoreML
import CryptoKit
#endif
import SwiftUI
import os

@MainActor
final class PlaybackPulse: ObservableObject {
    @Published var position: Double = 0
}

struct CaptureMicrophone: Identifiable, Equatable {
    let id: String
    let name: String

    init(id: String, name: String) {
        self.id = id
        self.name = name
    }

    init(_ port: AVAudioSessionPortDescription) {
        self.init(id: port.uid, name: port.portType == .builtInMic ? "iPhone 內建麥克風" : port.portName)
    }
}

enum CaptureInputError: LocalizedError {
    case unavailable
    var errorDescription: String? {
        "無法使用選定的麥克風。請重新連接，或改選「系統自動」。本次未開始錄音。"
    }
}

@MainActor
final class Workspace: NSObject, ObservableObject, AVAudioRecorderDelegate {
    @Published var recordings: [Recording] = []
    @Published var activeCapture: UUID?
    @Published var working: UUID?
    @Published private(set) var analysisID: UUID?
    @Published var timeline: Double = 0
    @Published var playbackID: UUID?
    /// The player for `playbackID` is kept but paused, so a video keeps showing its frame and subtitle.
    @Published private(set) var playbackPaused = false
    @Published private(set) var playingCueID: UUID?
    let playbackPulse=PlaybackPulse()
    private var playbackIndex=PlaybackCueIndex([])
    private var indexedCueCount=0
    private var playbackEnd: Double?
    private var playbackGeneration=UUID()
    private var desiredPlaybackRate: Float=1
    private var seeking=false
    @Published var progress: Double = 0
    @Published private(set) var liveTranscript = LiveTranscriptFeed()
    @Published var liveCaptureID: UUID? {
        // Live captions and video are watched, so keep the screen on. Auto-lock would send the app
        // to the background, which ends a movie and pauses the captions. Plain recording may still lock.
        didSet { UIApplication.shared.isIdleTimerDisabled = liveCaptureID != nil }
    }
    @Published private(set) var videoCapture: CameraMovieCapture?
    @Published private(set) var videoStarting = false
    @Published private(set) var videoFinalizing = false
    /// True once audio or the movie is actually being written (not while the camera is still starting).
    var captureRunning: Bool { activeCapture != nil && !videoStarting }
    /// The capture in progress is a movie, so the home screen can say 錄影 rather than 錄音.
    var capturingVideo: Bool { activeCapture.flatMap { get($0) }?.isVideo == true }
    private(set) var videoAngle: CGFloat = 90
    private var videoSaveTask: UIBackgroundTaskIdentifier = .invalid
    private let captureLog = Logger(subsystem: "com.example.blackbearlocal", category: "Capture")
    @Published var error: String?
    /// The error is a permission the person turned off; only the Settings app can change it.
    var errorNeedsSettings: Bool {
        error != nil && (error == LocalAudioError.denied.localizedDescription
            || error == CameraCaptureError.denied.localizedDescription)
    }
    private let store: LocalLibrary
    private var recorder: AVAudioRecorder?
    private var player: AVPlayer?
    private var job: Task<Void, Never>?
    private var timer: Timer?
    #if canImport(MLX)
    static let nativePackURL=URL.applicationSupportDirectory.appendingPathComponent("BlackBearNative",isDirectory:true)
    static let embeddedFolder=Bundle.main.resourceURL?.appendingPathComponent(BundledBlackBear.name,isDirectory:true)
    static let bundledModelMetadata=embeddedFolder.flatMap(BundledBlackBear.read)
    static let bundledPackURL=(bundledModelMetadata == nil ? nil : embeddedFolder)
    private let native=PhoneBlackBear(root:Workspace.nativePackURL,bundledRoot:Workspace.bundledPackURL)
    let bundledModel=Workspace.bundledModelMetadata
    @Published private(set) var legacyPackPresent=FileManager.default.fileExists(atPath:
        Workspace.nativePackURL.appendingPathComponent(NativePackManifest.filename).path)
    @Published var nativePackReady=Workspace.bundledPackURL != nil || FileManager.default.fileExists(atPath:
        Workspace.nativePackURL.appendingPathComponent(NativePackManifest.filename).path)
    @Published var nativeInstalling=false
    #if DEBUG
    let downloadRelease=Workspace.bundledPackURL == nil ? BlackBearDownload.bundled() : nil
    #else
    let downloadRelease:BlackBearDownload?=nil
    #endif
    @Published private(set) var nativeDownloading = false
    @Published private(set) var nativeDownloadBytes: Int64 = 0
    private var downloadJob: Task<Void,Never>?
    private var nativePreviewTask: Task<Void,Never>?
    #endif
    @Published private(set) var captureMicrophone: CaptureMicrophone?
    @Published private(set) var availableMicrophones: [CaptureMicrophone] = []
    private var captureBusy = false
    private var captureInterrupted = false
    private var requiredVideoInput: String?
    private var videoInputCheck: Task<Void, Never>?
    private var watchInbox: WatchInbox?
    private var drainingWatch = false
    private var watchDrainAgain = false
    /// Corrected text waiting for the person to accept or reject it; never applied automatically.
    @Published var watchCorrection: WatchCorrection?

    private func prepareAudioCategory(_ session: AVAudioSession, video: Bool) throws {
        let options: AVAudioSession.CategoryOptions
        if #available(iOS 26.0, *) { options = [.defaultToSpeaker, .allowBluetoothHFP] }
        else { options = [.defaultToSpeaker, .allowBluetooth] }
        try session.setCategory(.playAndRecord, mode: video ? .videoRecording : .default, options: options)
    }

    func discoverMicrophones(video: Bool, forSetup: Bool = false) {
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.environment["BLACKBEAR_UI_MIC_FIXTURE"] == "1" {
            availableMicrophones = [
                CaptureMicrophone(id: "fixture-phone", name: "iPhone 內建麥克風"),
                CaptureMicrophone(id: "fixture-usb", name: "測試 USB 麥克風")
            ]
            return
        }
        #endif
        guard activeCapture == nil, !captureBusy else { return }
        let session = AVAudioSession.sharedInstance()
        if forSetup {
            stopPlayback()
            do { try prepareAudioCategory(session, video: video) }
            catch { availableMicrophones = []; return }
        }
        let ports = (session.availableInputs ?? []).map { CaptureMicrophone($0) }
        if availableMicrophones != ports { availableMicrophones = ports }
    }

    private func startCaptureAudio(video: Bool, preferredInput: String?) async throws -> CaptureMicrophone {
        let session = AVAudioSession.sharedInstance()
        try prepareAudioCategory(session, video: video)
        try session.setActive(true)
        if let preferredInput {
            guard let port = session.availableInputs?.first(where: { $0.uid == preferredInput })
            else { throw CaptureInputError.unavailable }
            try session.setPreferredInput(port)
        } else if session.preferredInput != nil {
            try session.setPreferredInput(nil)
            try await Task.sleep(for: .milliseconds(100))
        }
        for _ in 0..<20 {
            try Task.checkCancellation()
            guard UIApplication.shared.applicationState == .active else { throw CancellationError() }
            if let actual = session.currentRoute.inputs.first,
               preferredInput == nil || actual.uid == preferredInput {
                return CaptureMicrophone(actual)
            }
            try await Task.sleep(for: .milliseconds(50))
        }
        throw CaptureInputError.unavailable
    }

    func captureRouteChanged(_ notification: Notification) {
        guard let id = activeCapture, !captureBusy, !videoFinalizing,
              let raw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: raw),
              [.oldDeviceUnavailable, .newDeviceAvailable, .noSuitableRouteForCategory, .routeConfigurationChange, .override].contains(reason)
        else { return }
        let session = AVAudioSession.sharedInstance()
        if videoCapture != nil {
            // iOS can renegotiate the built-in input just after opening the camera.
            // In automatic mode the capture session, not an input label, decides if the movie ends.
            videoInputCheck?.cancel()
            if requiredVideoInput == nil {
                captureMicrophone = session.currentRoute.inputs.first.map { CaptureMicrophone($0) }
                return
            }
            videoInputCheck = Task { [weak self] in
                do { try await Task.sleep(for: .milliseconds(700)) } catch { return }
                guard let self, self.activeCapture == id, !self.videoFinalizing else { return }
                let input = session.currentRoute.inputs.first
                switch CameraInputChange.resolve(required: self.requiredVideoInput, actual: input?.uid) {
                case .wait: break
                case .keepRecording: self.captureMicrophone = input.map { CaptureMicrophone($0) }
                case .finishRecording:
                    self.stopCapture(interrupted: true)
                    self.error = "指定的麥克風已斷開，已停止錄影並保留錄到的內容。"
                }
            }
            return
        }
        guard let captureMicrophone, session.currentRoute.inputs.first?.uid != captureMicrophone.id else { return }
        stopCapture(interrupted: true)
        error = "錄音輸入已變更，已停止並保留錄到的內容。"
    }
    private let live = LiveCapture()
    private var previewOrigin = 0.0
    private var previewPausedForLifecycle = false
    @Published private(set) var liveWentToBackground = false

    func suspendMetalForInactiveScene() {
        pauseTranscription()
        guard liveCaptureID != nil, !videoFinalizing else { return }
        previewPausedForLifecycle = true
        #if canImport(MLX)
        nativePreviewTask?.cancel(); nativePreviewTask = nil
        #endif
    }

    func enterBackground() {
        suspendMetalForInactiveScene()
        stopPlayback()
        guard let id = activeCapture, let item = get(id) else { return }
        if item.isVideo {
            if !videoStarting { stopCapture() }
        } else if liveCaptureID == id {
            liveWentToBackground = true
            checkpointLivePreview(id)
        } else if let recorder, !recorder.isRecording {
            stopCapture(interrupted: true)
        }
    }

    func returnToForeground() {
        guard let id = activeCapture, previewPausedForLifecycle else { return }
        previewPausedForLifecycle = false
        guard liveCaptureID == id, !videoFinalizing, let item = get(id) else { return }
        #if DEBUG && targetEnvironment(simulator)
        if ProcessInfo.processInfo.environment["BLACKBEAR_LIVE_UI_FIXTURE"] == "1" { return }
        #endif
        if !item.isVideo && !live.isRunning {
            stopCapture(interrupted: true)
            error = "錄音已中斷，已保留錄到的內容。"
            return
        }
        #if canImport(MLX)
        if let profile = item.captureProfile {
            previewNative(id, profile: profile, from: previewOrigin)
        }
        #endif
    }

    func audioInterruption(_ notification: Notification) {
        guard let id = activeCapture, get(id)?.isVideo != true,
              let type = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
              type == AVAudioSession.InterruptionType.began.rawValue else { return }
        stopCapture(interrupted: true)
        error = "麥克風被系統中斷，已保留錄到的內容。"
    }

    private func checkpointLivePreview(_ id: UUID) {
        guard var item = get(id) else { return }
        item.livePreviewCues = liveTranscript.savedCues()
        item.livePreviewHadBackgroundGap = liveWentToBackground
        // Keep the in-memory library untouched while recording; this is a recovery checkpoint.
        try? store.write(item, allowWhileLocked: true)
    }

    override init() {
        let root = URL.applicationSupportDirectory.appendingPathComponent("Recordings", isDirectory: true)
        #if DEBUG && targetEnvironment(simulator)
        let useFixture = ProcessInfo.processInfo.environment["BLACKBEAR_UI_FIXTURE"] == "1"
        store = LocalLibrary(root: useFixture
            ? FileManager.default.temporaryDirectory.appendingPathComponent("BlackBearUITest-" + UUID().uuidString, isDirectory: true)
            : root)
        #else
        store = LocalLibrary(root: root)
        #endif
        super.init()
        do {
            try store.makeRoot()
            #if DEBUG && targetEnvironment(simulator)
            if useFixture { try seedUIFixture() }
            #endif
            recordings = try store.all()
            #if DEBUG && targetEnvironment(simulator)
            if useFixture && ["1", "video"].contains(ProcessInfo.processInfo.environment["BLACKBEAR_LIVE_UI_FIXTURE"] ?? "") {
                try seedLiveUIFixture()
            }
            #if canImport(MLX)
            if useFixture && ProcessInfo.processInfo.environment["BLACKBEAR_UI_SHOW_CAPTURE_SETUP"] == "1" { nativePackReady = true }
            #endif
            if useFixture, let mode = ProcessInfo.processInfo.environment["BLACKBEAR_UI_WATCH_FIXTURE"], ["1", "correction"].contains(mode) {
                try seedWatchFixture(correction: mode == "correction")
            }
            if useFixture && ProcessInfo.processInfo.environment["BLACKBEAR_UI_LARGE_FIXTURE"] == "1" { try seedLargeFixture() }
            #endif
        }
        catch { self.error = error.localizedDescription }
        #if DEBUG && targetEnvironment(simulator)
        // A UI-test library is temporary: never acknowledge (and so delete) a real watch recording into it.
        if useFixture { return }
        #endif
        watchInbox = WatchInbox { [weak self] in Task { @MainActor in self?.drainWatchInbox() } }
        drainWatchInbox()
    }

    #if DEBUG && targetEnvironment(simulator)
    /// App Store screenshots (BLACKBEAR_UI_STORE=1): believable content instead of test strings. Tests never set it.
    private var marketingFixture: Bool { ProcessInfo.processInfo.environment["BLACKBEAR_UI_STORE"] == "1" }

    /// A quiet 440 Hz tone, standing in for speech, so playback and the duration read like a real recording.
    private func writeTone(seconds: Int, to url: URL) throws {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16_000),
              let data = buffer.floatChannelData?[0] else { throw LocalAudioError.unreadable }
        buffer.frameLength = 16_000
        for i in 0..<16_000 { data[i] = 0.01 * sin(Float(i) * 2 * .pi * 440 / 16_000) }
        let audio = try AVAudioFile(forWriting: url, settings: format.settings)
        for _ in 0..<seconds { try audio.write(from: buffer) }
    }

    private func seedStoreFixture() throws {
        func cues(_ lines: [(String, String?, Bool)], step: Double) -> [Cue] {
            lines.enumerated().map { i, line in
                Cue(start: Double(i) * step, end: Double(i + 1) * step, text: line.0, speaker: line.1, flagged: line.2)
            }
        }
        // Fixed clock times, so the list reads naturally under the 9:41 status bar of the screenshots.
        func day(_ daysAgo: Int, _ hour: Int, _ minute: Int) -> Date {
            let calendar = Calendar.current
            let date = calendar.date(byAdding: .day, value: -daysAgo, to: Date()) ?? Date()
            return calendar.date(bySettingHour: hour, minute: minute, second: 0, of: date) ?? date
        }
        var interview = Recording(title: "大稻埕老街訪談", audio: "sample.caf")
        interview.status = .complete
        interview.engine = "BlackBear 裝置端"
        interview.glossary = "大稻埕、迪化街、霞海城隍廟"
        interview.created = day(0, 8, 20)
        interview.cues = cues([
            ("今天我們在迪化街，請您先介紹一下這間店。", "主持人", false),
            ("這間南北貨是我阿公開的，到我已經第三代了。", "受訪者", false),
            ("過年前最忙，整條街都是來買年貨的人。", "受訪者", false),
            ("這幾年來買東西的客人有什麼不一樣？", "主持人", false),
            ("年輕人變多了，很多是看到網路介紹專程來的。", "受訪者", true),
            ("也有觀光客會問烏魚子怎麼挑，我們就慢慢講。", "受訪者", false),
            ("霞海城隍廟就在旁邊，平常拜拜的人多嗎？", "主持人", false),
            ("很多人來求姻緣，假日的時候香火很旺。", "受訪者", true),
            ("最後想請您說說，對這條街的期待。", "主持人", false),
            ("希望老店都能留下來，讓下一代也知道這裡的故事。", "受訪者", false),
        ], step: 6)
        try writeTone(seconds: 62, to: store.audioURL(interview))
        try store.write(interview)
        let others: [(String, Date, [(String, String?, Bool)])] = [
            ("社會學導論・第三週", day(1, 14, 10), [
                ("上週講到社會化，今天要談的是家庭和學校扮演的角色。", nil, false),
                ("請大家想一想，你第一次覺得自己是大人是什麼時候？", nil, false),
                ("下課前會發下這週的閱讀材料，下次上課前要讀完。", nil, false)]),
            ("產品週會", day(3, 10, 0), [
                ("這週的 demo 先排在週四下午，大家記得留時間。", "主持人", false),
                ("API 文件我今天會更新，晚一點貼到群組。", "工程", false),
                ("使用者回饋主要是字幕的字太小，下一版會加放大選項。", "設計", false)]),
            // Taigi speech, shown as the Mandarin subtitles the 台語 mode actually produces (not Hanji or Tâi-lô).
            ("阿嬤講古（台語）", day(7, 19, 30), [
                ("我們小時候，左右鄰居都會一起過年。", nil, false),
                ("那時候沒什麼東西可以吃，一碗米糕就很開心了。", nil, false)]),
        ]
        for (title, created, lines) in others {
            var r = Recording(title: title, audio: UUID().uuidString + ".caf")
            r.status = .complete
            r.engine = "BlackBear 裝置端"
            r.created = created
            r.cues = cues(lines, step: 6)
            try FileManager.default.linkItem(at: store.audioURL(interview), to: store.audioURL(r))
            try store.write(r)
        }
        let said = "明天早上九點記得打電話給王老師"
        var note = Recording(title: Self.watchTitle(said), audio: UUID().uuidString + ".caf")
        note.status = .complete
        note.engine = WatchPacket.engineLabel("ctc+3gram")
        note.language = "zh"
        note.created = day(0, 9, 26)
        note.cues = [Cue(start: 0, end: 4.2, text: said)]
        note.watch = WatchOrigin(decoder: "ctc+3gram", watchText: said, greedyText: said)
        try FileManager.default.linkItem(at: store.audioURL(interview), to: store.audioURL(note))
        try store.write(note)
    }

    private func seedUIFixture() throws {
        if marketingFixture { return try seedStoreFixture() }
        var recording = Recording(title: "地方訪談：鐵道與老街", audio: "sample.caf")
        recording.status = .complete
        recording.engine = "BlackBear 裝置端"
        recording.glossary = "OpenFormosa、鹿港"
        recording.cues = [
            Cue(start:0,end:6.4,text:"今天在臺北車站集合，我們等一下去大稻埕。",speaker:"主持人"),
            Cue(start:6.4,end:12.8,text:"老街那邊可以先問陳老師。",speaker:"來賓",flagged:true),
            Cue(start:12.8,end:19.2,text:"OpenFormosa 的研究也會用到這份資料。",speaker:"主持人"),
            Cue(start:19.2,end:24,text:"下午在河邊錄第二段。",speaker:"來賓",flagged:true)
        ]
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 16_000),
              let data = buffer.floatChannelData?[0] else { throw LocalAudioError.unreadable }
        buffer.frameLength = 16_000
        for i in 0..<16_000 { data[i] = 0.01 * sin(Float(i) * 2 * .pi * 440 / 16_000) }
        let audio = try AVAudioFile(forWriting:store.audioURL(recording),settings:format.settings)
        for _ in 0..<24 { try audio.write(from:buffer) }
        try store.write(recording)
    }
    /// A watch dictation as `importWatch` stores it; with `correction`, BlackBear's preview is already waiting
    /// (the simulator has no native pack to compute one), so the sheet and "採用修正" can be exercised.
    private func seedWatchFixture(correction: Bool) throws {
        guard let sample = recordings.first(where: { $0.audio == "sample.caf" }) else { return }
        var recording = Recording(title: "Apple Watch 聽寫", audio: UUID().uuidString + ".caf")
        recording.status = .complete
        recording.engine = WatchPacket.engineLabel("ctc+3gram")
        recording.language = "zh"
        recording.cues = [Cue(start: 0, end: 3.2, text: "請在週五前更新專案進度"),
                          Cue(start: 3.6, end: 6.4, text: "巷口那家魯肉飯今天公休")]
        recording.watch = WatchOrigin(decoder: "ctc+3gram", watchText: "請在週五前更新專案進度巷口那家魯肉飯今天公休",
                                      greedyText: "請在週五前更新專案近度巷口那家魯肉飯今天公休")
        try FileManager.default.copyItem(at: store.audioURL(sample), to: store.audioURL(recording))
        try commit(recording)
        guard correction else { return }
        let after = ["請在週五前更新專案進度。", "巷口那家滷肉飯今天公休。"]
        watchCorrection = WatchCorrection(id: recording.id, basis: recording.cues, items: zip(recording.cues, after).map {
            .init(id: $0.id, start: $0.start, end: $0.end, before: $0.text, after: $1)
        })
    }
    /// A full library and one 800-cue transcript, for scrolling and search performance under UI tests.
    private func seedLargeFixture() throws {
        guard let sample = recordings.first(where: { $0.audio == "sample.caf" }) else { return }
        let lines = ["今天在臺北車站集合，我們等一下去大稻埕。", "老街那邊可以先問陳老師。",
                     "OpenFormosa 的研究也會用到這份資料。", "下午在河邊錄第二段，記得帶備用電池。"]
        for i in 0..<40 {
            var r = Recording(title: "田野紀錄 \(i + 1)", audio: UUID().uuidString + ".caf")
            r.status = .complete
            r.created = Date(timeIntervalSinceNow: -Double(i + 1) * 3_600)
            for j in 0..<4 { r.cues.append(Cue(start: Double(j) * 6, end: Double(j) * 6 + 6, text: lines[(j + i) % 4])) }
            // Hard links: 40 entries without 40 copies of the audio.
            try FileManager.default.linkItem(at: store.audioURL(sample), to: store.audioURL(r))
            try commit(r)
        }
        var long = Recording(title: "長篇壓力測試", audio: UUID().uuidString + ".caf")
        long.status = .complete
        for i in 0..<800 {
            let start = Double(i) * 6.4
            let text: String = "第 \(i + 1) 段：" + lines[i % 4]
            let speaker: String = i % 3 == 0 ? "主持人" : "來賓"
            long.cues.append(Cue(start: start, end: start + 6.4, text: text, speaker: speaker, flagged: i % 37 == 0))
        }
        try FileManager.default.linkItem(at: store.audioURL(sample), to: store.audioURL(long))
        try commit(long)
    }
    private func seedLiveUIFixture() throws {
        guard let sample = recordings.first else { return }
        var recording = Recording(title: "現場訪談", audio: UUID().uuidString + ".caf", status: .recording)
        recording.containsVideo = ProcessInfo.processInfo.environment["BLACKBEAR_LIVE_UI_FIXTURE"] == "video"
        recording.captureProfile = TaiwanCaptureProfile(mode: .mandarinMixed, words: "")
        try FileManager.default.copyItem(at: store.audioURL(sample), to: store.audioURL(recording))
        try commit(recording)
        activeCapture = recording.id
        liveCaptureID = recording.id
        timeline = 90
        if marketingFixture {
            // Seven lines fit the 6.9" screen without a half-cut card at the top.
            let lines = ["這一帶的街屋很多是百年前留下來的，立面很有特色。",
                         "左手邊這間中藥行，現在由第四代經營。", "老闆說過年前最忙，整條街都是買年貨的人。",
                         "再往前就是霞海城隍廟，很多人專程來拜月老。", "等一下會訪問廟方的志工，請大家先準備問題。",
                         "等一下的 schedule 我會傳到群組。", "三點在廟口集合，接著去看布行。"]
            for (i, text) in lines.enumerated() {
                liveTranscript.receive(text, at: Double(i) * 13, closesWindow: false)
                liveTranscript.receive(text, at: Double(i) * 13, closesWindow: true)
            }
            liveTranscript.receive("接下來想請您說說這條街的故事。", at: 89.6, closesWindow: false)
            return
        }
        for i in 0..<14 {
            let time = Double(i) * 6.4
            let text = i == 0 ? "開場：今天在臺北車站集合，先確認路線，再出發去大稻埕。"
                : "第 \(i) 段：我們沿著老街走，順便記下地名和受訪者提到的細節。"
            liveTranscript.receive(text, at: time, closesWindow: false)
            liveTranscript.receive(text, at: time, closesWindow: true)
        }
        liveTranscript.receive("接下來想請你說說鹿港的故事。", at: 89.6, closesWindow: false)
    }
    #endif

    #if canImport(MLX)
    func recordVideo(profile: TaiwanCaptureProfile, front: Bool, angle: CGFloat, preferredInput: String? = nil,
                     onPreparing: (UUID) -> Void) async -> UUID? {
        guard activeCapture == nil, working == nil, !captureBusy, !nativeInstalling else {
            error = LocalAudioError.busy.localizedDescription; return nil
        }
        guard nativePackReady else { error = NativeBlackBearError.packMissing.localizedDescription; return nil }
        captureBusy = true
        defer { captureBusy = false }
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            error = CameraCaptureError.denied.localizedDescription; return nil
        }
        guard await AVAudioApplication.requestRecordPermission() else {
            error = LocalAudioError.denied.localizedDescription; return nil
        }
        stopPlayback()
        var recording = Recording(title: "新錄影 \(Date().formatted(date: .abbreviated, time: .shortened))",
                                  audio: UUID().uuidString + ".mov", status: .recording)
        recording.containsVideo = true
        recording.captureProfile = profile
        recording.language = profile.mode.language
        recording.glossary = profile.words
        let capture = CameraMovieCapture()
        let id = recording.id
        do {
            captureInterrupted = false
            try commit(recording)
            previewOrigin = 0
            previewPausedForLifecycle = false
            liveWentToBackground = false
            liveTranscript = LiveTranscriptFeed()
            timeline = 0
            videoAngle = angle
            requiredVideoInput = preferredInput
            videoCapture = capture
            videoStarting = true
            liveCaptureID = id
            activeCapture = id
            onPreparing(id)
            captureMicrophone = try await startCaptureAudio(video: true, preferredInput: preferredInput)
            try await capture.start(url: store.audioURL(recording), angle: angle, position: front ? .front : .back,
                                    requiredInput: preferredInput) { [weak self] issue in
                self?.finishVideo(id, issue: issue)
            }
            guard activeCapture == id, !videoFinalizing else { return id }
            videoStarting = false
            if UIApplication.shared.applicationState == .background {
                stopCapture(interrupted: true)
                return id
            }
            captureMicrophone = AVAudioSession.sharedInstance().currentRoute.inputs.first.map { CaptureMicrophone($0) }
            beginClock()
            previewNative(id, profile: profile)
            return id
        } catch {
            let failure = error as NSError
            captureLog.error("Video start failed (\(failure.domain, privacy: .public): \(failure.code), app state \(UIApplication.shared.applicationState.rawValue))")
            activeCapture = nil
            liveCaptureID = nil
            videoStarting = false
            videoCapture = nil
            videoInputCheck?.cancel(); videoInputCheck = nil
            requiredVideoInput = nil
            videoFinalizing = false
            captureMicrophone = nil
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            endVideoSaveTask()
            if get(id) != nil {
                let size = (try? store.audioURL(recording).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                if size > 0 { update(id) { $0.status = .interrupted } }
                else { remove(id) }
            }
            if !(error is CancellationError) { self.error = error.localizedDescription }
            return nil
        }
    }
    #endif

    private func startVideoSaveTask() {
        guard videoSaveTask == .invalid else { return }
        videoSaveTask = UIApplication.shared.beginBackgroundTask(withName: "Save BlackBear movie") { [weak self] in
            self?.endVideoSaveTask()
        }
    }

    private func endVideoSaveTask() {
        guard videoSaveTask != .invalid else { return }
        UIApplication.shared.endBackgroundTask(videoSaveTask)
        videoSaveTask = .invalid
    }

    private func finishVideo(_ id: UUID, issue: Error?) {
        guard activeCapture == id, let recording = get(id) else { endVideoSaveTask(); return }
        startVideoSaveTask()
        videoStarting = false
        videoFinalizing = true
        #if canImport(MLX)
        nativePreviewTask?.cancel(); nativePreviewTask = nil
        #endif
        let preview = liveTranscript.savedCues()
        let videoRouteInterrupted = captureInterrupted
        Task {
            defer { endVideoSaveTask() }
            let asset = AVURLAsset(url: store.audioURL(recording))
            let duration = (try? await asset.load(.duration).seconds) ?? 0
            let videoTracks = (try? await asset.loadTracks(withMediaType: .video)) ?? []
            let audioTracks = (try? await asset.loadTracks(withMediaType: .audio)) ?? []
            guard activeCapture == id else { return }
            videoCapture = nil
            videoInputCheck?.cancel(); videoInputCheck = nil
            requiredVideoInput = nil
            videoFinalizing = false
            liveCaptureID = nil
            activeCapture = nil
            captureMicrophone = nil
            endClock()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            let valid = duration.isFinite && duration > 0 && !videoTracks.isEmpty
            let saved = CameraCaptureError.movieWasSaved(issue)
            // Stopping on request reports no error. An error with a playable file means the system
            // ended the movie early; that must not look like a normal, finished recording.
            let endedBySystem = issue != nil
            if valid {
                update(id) {
                    $0.status = saved && !endedBySystem && !videoRouteInterrupted && !audioTracks.isEmpty ? .new : .interrupted
                    $0.livePreviewCues = preview.compactMap { cue in
                        guard cue.start < duration else { return nil }
                        return Cue(start: cue.start, end: min(duration, cue.end), text: cue.text)
                    }
                }
            } else {
                // An unreadable nonempty movie might be recoverable; never delete it on validation failure.
                let size = (try? store.audioURL(recording).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                if size == 0 { remove(id) }
                else { update(id) { $0.status = .interrupted } }
            }
            if !valid || !saved || endedBySystem || audioTracks.isEmpty {
                self.error = CameraCaptureError.finishMessage(issue, usableVideo: valid, hasAudio: !audioTracks.isEmpty)
            }
        }
    }

    func record(profile:TaiwanCaptureProfile?=nil, preferredInput: String? = nil) async -> UUID? {
        let withCaptions=profile != nil
        if withCaptions {
            #if canImport(MLX)
            guard nativePackReady else { error = NativeBlackBearError.packMissing.localizedDescription; return nil }
            guard !nativeInstalling else { error = LocalAudioError.busy.localizedDescription; return nil }
            #else
            error = NativeBlackBearError.packMissing.localizedDescription; return nil
            #endif
        }
        guard activeCapture == nil, working == nil, !captureBusy else { error = LocalAudioError.busy.localizedDescription; return nil }
        captureBusy = true
        defer { captureBusy = false }
        guard await AVAudioApplication.requestRecordPermission() else {
            error = LocalAudioError.denied.localizedDescription; return nil
        }
        stopPlayback()
        let record:Recording = {
            var value=Recording(title:"新錄音 \(Date().formatted(date:.abbreviated,time:.shortened))",
                                audio:UUID().uuidString+(withCaptions ? ".caf" : ".m4a"),status:.recording)
            value.captureProfile=profile
            value.language=profile?.mode.language
            value.glossary=profile?.words ?? ""
            return value
        }()
        do {
            captureMicrophone = try await startCaptureAudio(video: false, preferredInput: preferredInput)
            if withCaptions {
                previewOrigin = 0
                previewPausedForLifecycle = false
                liveWentToBackground = false
                liveTranscript = LiveTranscriptFeed()
                try live.start(url: store.audioURL(record),onWriteError: { [weak self] e in
                        guard let self, self.activeCapture == record.id else { return }
                        self.stopCapture(interrupted: true)
                        self.error = e.localizedDescription
                    })
                try commit(record)
                liveCaptureID = record.id
                activeCapture = record.id
                timeline = 0
                beginClock()
                #if canImport(MLX)
                if let profile { previewNative(record.id,profile:profile) }
                #endif
                return record.id
            }
            let r = try AVAudioRecorder(url: store.audioURL(record), settings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 44100,
                AVNumberOfChannelsKey: 1, AVEncoderBitRateKey: 96000
            ])
            r.delegate = self
            guard r.prepareToRecord(), r.record() else { throw LocalAudioError.unreadable }
            do { try commit(record) }
            catch {
                r.stop()
                try? FileManager.default.removeItem(at: store.audioURL(record))
                throw error
            }
            recorder = r
            activeCapture = record.id
            timeline = 0
            beginClock()
            return record.id
        } catch {
            if withCaptions { live.stop() }
            try? FileManager.default.removeItem(at: store.audioURL(record))
            captureMicrophone = nil
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            if !(error is CancellationError) { self.error = error.localizedDescription }
            return nil
        }
    }

    func stopCapture(interrupted: Bool = false) {
        guard let id = activeCapture else { return }
        if let videoCapture {
            guard !videoStarting, !videoFinalizing else { return }
            captureInterrupted = interrupted
            startVideoSaveTask()
            videoFinalizing = true
            #if canImport(MLX)
            nativePreviewTask?.cancel(); nativePreviewTask = nil
            #endif
            videoCapture.stop()
            return
        }
        let isLive = liveCaptureID == id
        let preview = isLive ? liveTranscript.savedCues() : []
        previewPausedForLifecycle = false
        activeCapture = nil
        captureMicrophone = nil
        if liveCaptureID != nil { live.stop(); liveCaptureID = nil }
        #if canImport(MLX)
        nativePreviewTask?.cancel(); nativePreviewTask = nil
        #endif
        recorder?.stop()
        recorder = nil
        endClock()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        if var item = get(id) {
            item.status = interrupted ? .interrupted : .new
            if isLive {
                item.livePreviewCues = preview
                item.livePreviewHadBackgroundGap = liveWentToBackground
            }
            do {
                try store.write(item, allowWhileLocked: UIApplication.shared.applicationState != .active)
                publish(item)
            } catch { self.error = error.localizedDescription }
        }
    }

    nonisolated func audioRecorderDidFinishRecording(_ recorder: AVAudioRecorder, successfully flag: Bool) {
        let source = ObjectIdentifier(recorder)
        Task { @MainActor [weak self] in
            guard let self, let r = self.recorder, ObjectIdentifier(r) == source,
                  self.activeCapture != nil else { return }
            self.stopCapture(interrupted: !flag)
        }
    }

    func importFile(_ source: URL) async -> UUID? {
        guard working == nil && activeCapture == nil else { error = LocalAudioError.busy.localizedDescription; return nil }
        let ext = source.pathExtension.lowercased().filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        var r = Recording(title: source.deletingPathExtension().lastPathComponent,
                          audio: UUID().uuidString + "." + (ext.isEmpty ? "m4a" : ext))
        let dest = store.audioURL(r)
        do {
            r.containsVideo = try await Task.detached(priority: .userInitiated) {
                let access = source.startAccessingSecurityScopedResource()
                defer { if access { source.stopAccessingSecurityScopedResource() } }
                try FileManager.default.copyItem(at: source, to: dest)
                let asset = AVURLAsset(url: dest)
                let tracks = try await asset.loadTracks(withMediaType: .audio)
                guard !tracks.isEmpty else { throw LocalAudioError.unreadable }
                return try await !asset.loadTracks(withMediaType: .video).isEmpty
            }.value
            try commit(r)
            return r.id
        } catch {
            try? FileManager.default.removeItem(at: dest)
            self.error = error.localizedDescription
            return nil
        }
    }

    #if canImport(MLX)
    private func previewNative(_ id:UUID,profile:TaiwanCaptureProfile,from start: Double = 0) {
        guard UIApplication.shared.applicationState == .active else { previewPausedForLifecycle = true; return }
        if let camera = videoCapture, !camera.hasLivePCM { liveTranscript.stopPreview(); return }
        guard let (task,prompt)=try? NativeOptions(profile).route() else { liveTranscript.stopPreview(); return }
        nativePreviewTask=Task {
            var origin=start, sent=start
            let step=0.64
            var lastCameraAudio = videoCapture?.audioDuration ?? 0
            var lastCameraProgress = ContinuousClock.now
            while !Task.isCancelled && activeCapture==id && UIApplication.shared.applicationState == .active {
                let now = videoCapture?.audioDuration ?? live.duration
                if videoCapture != nil {
                    if now > lastCameraAudio {
                        lastCameraAudio = now
                        lastCameraProgress = .now
                    } else if lastCameraProgress.duration(to: .now) > .seconds(4) {
                        // Measure an actual stall, not the accumulated difference between two clocks.
                        // Wait for PCM to recover without ending the movie or this loop.
                        if liveTranscript.notice != .lagging { liveTranscript.advance(to: origin, lagging: true) }
                        try? await Task.sleep(for: .milliseconds(200))
                        continue
                    }
                }
                if now-origin>12.8 {
                    origin=floor(now/6.4)*6.4
                    sent=origin
                    previewOrigin=origin
                    liveTranscript.advance(to:origin,lagging:true)
                }
                let end=min(origin+6.4,floor(now/step)*step)
                if end-sent<step-0.001 {
                    try? await Task.sleep(for:.milliseconds(160))
                    continue
                }
                let slice = videoCapture != nil ? videoCapture?.snapshot(from: origin, to: end)
                                                : live.snapshot(from: origin, to: end)
                guard let (a,rate) = slice else {
                    try? await Task.sleep(for:.milliseconds(160))
                    continue
                }
                sent=end
                do {
                    let pcm=try await Task.detached(priority:.userInitiated) { try PhonePCM.preview(a,rate:rate) }.value
                    try Task.checkCancellation()
                    guard UIApplication.shared.applicationState == .active else { return }
                    let preview=try await native.inference(pcm:pcm,task:task,
                        prompt:prompt+"只寫出目前聽到的內容。",maxTokens:80)
                    guard activeCapture==id && !Task.isCancelled else { return }
                    let closesWindow=end>=origin+6.4-0.001
                    liveTranscript.receive(preview,at:origin,through:end,closesWindow:closesWindow)
                    if closesWindow { origin=end; previewOrigin=end }
                } catch {
                    if !Task.isCancelled && activeCapture==id {
                        liveTranscript.stopPreview()
                    }
                    return
                }
            }
        }
    }

    func installNativePack(_ folder: URL) {
        guard bundledModel == nil && !nativeInstalling && !nativeDownloading && working == nil && activeCapture == nil else { error = LocalAudioError.busy.localizedDescription; return }
        nativeInstalling = true
        Task {
            defer { nativeInstalling = false }
            do { try await native.install(from:folder); nativePackReady=true; legacyPackPresent=true }
            catch { self.error = error.localizedDescription }
        }
    }

    func downloadNativePack() {
        guard let release=downloadRelease, !nativeDownloading, !nativeInstalling,
              working == nil, activeCapture == nil else { return }
        nativeDownloading = true
        // Reserve the engine so a new live job cannot start during installation.
        nativeInstalling = true
        let cache = URL.applicationSupportDirectory.appendingPathComponent("BlackBearDownloads",isDirectory:true)
        downloadJob = Task {
            defer { nativeDownloading=false; nativeInstalling=false; downloadJob=nil }
            do {
                let folder = try await release.fetch(cache:cache) { [weak self] count in
                    await MainActor.run { self?.nativeDownloadBytes=count }
                }
                try Task.checkCancellation()
                nativeDownloading = false
                try await native.install(from:folder,managedDownload:true)
                nativePackReady=true
                legacyPackPresent=true
                nativeDownloadBytes=0
            } catch is CancellationError {
                // Checkpoints remain available when the user presses Resume.
            } catch {
                if !Task.isCancelled { self.error=error.localizedDescription }
            }
        }
    }

    func pauseModelDownload() { if nativeDownloading { downloadJob?.cancel() } }

    private func installedModelID(legacy:Bool=false) throws -> String {
        if !legacy,let bundledModel { return bundledModel.modelID }
        let root=Self.nativePackURL
        let release=try NativePackManifest.read(root)
        let marker=root.appendingPathComponent("installed-generation.txt")
        if let identifier=try? String(contentsOf:marker,encoding:.utf8), !identifier.isEmpty {
            return release.checkpoint+":"+identifier
        }
        // Legacy packs copied by Xcode have no install generation yet.
        let w=root.appendingPathComponent("barbet_mlx/model.safetensors")
        let values=try w.resourceValues(forKeys:[.fileSizeKey,.contentModificationDateKey])
        return release.checkpoint+":legacy:\(values.fileSize ?? 0):\(values.contentModificationDate?.timeIntervalSince1970 ?? 0)"
    }

    private func canUseLegacy(_ settings:SavedTranscription) -> Bool {
        legacyPackPresent && (try? installedModelID(legacy:true)) == settings.modelID
    }

    var pendingLegacyCount:Int {
        let legacy=try? installedModelID(legacy:true)
        return recordings.filter {
            guard $0.status == .interrupted,$0.progressSeconds>0 else { return false }
            return $0.transcriptionSettings.map { $0.modelID==legacy } ?? true
        }.count
    }

    func removeOldModelCopy() {
        guard bundledModel != nil,legacyPackPresent,!nativeInstalling,activeCapture==nil,working==nil else { return }
        nativeInstalling=true
        Task {
            defer { nativeInstalling=false }
            do { try await native.removeLegacyPack(); legacyPackPresent=false }
            catch { self.error=error.localizedDescription }
        }
    }

    func canResumeDirectly(_ r:Recording) -> Bool {
        guard nativePackReady, !nativeInstalling, !nativeDownloading, r.status == .interrupted,
              r.progressSeconds>0, let saved=r.transcriptionSettings, !saved.usesLegacySessionHotwords else { return false }
        return (try? installedModelID()) == saved.modelID || canUseLegacy(saved)
    }

    func resumeBlackBear(_ r:Recording) {
        guard canResumeDirectly(r),let saved=r.transcriptionSettings else { return }
        nativeTranscribe(r.id,options:NativeOptions(saved))
    }

    func nativeTranscribe(_ id: UUID, options: NativeOptions, restart: Bool = false) {
        guard nativePackReady else { error = NativeBlackBearError.packMissing.localizedDescription; return }
        guard working == nil && activeCapture == nil && !nativeInstalling else { error = LocalAudioError.busy.localizedDescription; return }
        guard var rec = get(id) else { return }
        guard restart || ![.complete,.noSpeech].contains(rec.status) || rec.progressSeconds == 0 && rec.cues.isEmpty
        else { error="這份逐字稿已完成。若要重轉，請先選擇保留上一版。"; return }
        let selected: SavedTranscription
        var useLegacy=false
        do {
            let modelID=try installedModelID()
            if !restart,rec.progressSeconds>0 && (rec.engine != "BlackBear 裝置端" || rec.language != options.language) {
                error = "目前進度使用的引擎或語言不同。要更改請選重新轉錄，原稿會保留。"
                return
            }
            if !restart, rec.progressSeconds>0, let saved=rec.transcriptionSettings {
                if saved.modelID != modelID {
                    guard canUseLegacy(saved) else {
                        error="本機模型已更換。請選「重新轉錄」，舊稿會保留。"; return
                    }
                    useLegacy=true
                }
                guard NativeOptions(saved)==options else {
                    error="續轉必須沿用原本的語言、專名和提示詞。要更改請選「重新轉錄」。"; return
                }
                selected=saved
            } else { selected=try options.saved(modelID:modelID,segmentation: !restart && rec.progressSeconds>0 ? nil : .pauseAwareV1) }
        } catch { self.error = error.localizedDescription; return }
        let obsolete = restart ? rec.transcriptionRun : nil
        if restart {
            do { try archiveTranscript(rec) }
            catch { self.error = error.localizedDescription; return }
            rec.progressSeconds=0
            rec.cues=[]
            rec.transcriptionRun=nil
        }
        let run=rec.transcriptionRun ?? UUID()
        rec.transcriptionRun=run
        rec.transcriptionSettings=selected
        rec.status = .inProgress
        rec.engine = "BlackBear 裝置端"
        rec.language = selected.language
        rec.glossary = selected.hotwords
        do { try commit(rec) } catch { self.error = error.localizedDescription; return }
        store.clearDeltas(id,run:obsolete)
        let offset=rec.progressSeconds, url=audioFile(for:rec), journalStore=store
        let resumeWithLegacy=useLegacy
        working=id; progress=0
        job = Task {
            defer { working = nil; job = nil }
            do {
                let duration=try await AVURLAsset(url:url).load(.duration).seconds
                guard duration.isFinite && duration>0 && duration<3_600_000 && offset<=duration+0.08
                else { throw NativeBlackBearError.unsupportedAudio }
                let pendingSource=await Task.detached(priority:.userInitiated) { PhonePCM.Source(url) }.value
                var start=offset, sinceSnapshot=0
                progress=min(1,offset/duration)
                while start < duration-0.015 {
                    try Task.checkCancellation()
                    let limit=selected.segmentation == .pauseAwareV1
                        ? PauseBoundary.readEnd(from:start,duration:duration)
                        : min(start+PauseBoundary.maximumSeconds,duration)
                    let rawPCM=try await pendingSource.samples(start:start,end:limit)
                    try Task.checkCancellation()
                    var end=limit
                    var pcm=rawPCM
                    if selected.segmentation == .pauseAwareV1, limit<duration-0.015,
                       let cut=PauseBoundary.cutSample(in:rawPCM) {
                        end=start+Double(cut)/Double(PauseBoundary.sampleRate)
                        pcm=Array(rawPCM.prefix(cut))
                    }
                    var result=try await native.inference(pcm:pcm,task:selected.task,prompt:selected.prompt,maxTokens:112,legacy:resumeWithLegacy)
                    try Task.checkCancellation()
                    if selected.outputJSON, let data=result.data(using:.utf8),
                       let object=try? JSONSerialization.jsonObject(with:data) as? [String:Any],
                       let text=object["transcript"] as? String { result=text }
                    let silent=result.isEmpty || ["（沒有語音）","(沒有語音)","沒有語音"].contains(result)
                    let delta=TranscriptDelta(from:start,to:end,cue:silent ? nil : Cue(start:start,end:end,text:result,
                                              flagged:selected.outputJSON && result.hasPrefix("{")))
                    try await Task.detached(priority:.utility) { try journalStore.writeDelta(delta,recording:id,run:run) }.value
                    // Publish a successful disk write even if cancellation arrived during IO.
                    guard var current=get(id), current.transcriptionRun==run, delta.apply(to:&current)
                    else { throw LocalAudioError.busy }
                    publish(current)
                    progress=end/duration
                    start=end
                    sinceSnapshot+=1
                    if sinceSnapshot>=32 {
                        try commit(current)
                        store.clearDeltas(id,run:run)
                        sinceSnapshot=0
                    }
                }
                guard var final=get(id) else { throw LocalAudioError.busy }
                final.status=final.cues.isEmpty ? .noSpeech : .complete
                final.transcriptionRun=nil
                try commit(final)
                store.clearDeltas(id,run:run)
            } catch {
                if var pause=get(id),pause.transcriptionRun==run {
                    pause.status = .interrupted
                    do {
                        try commit(pause)
                        store.clearDeltas(id,run:run)
                    } catch {
                        publish(pause)
                        self.error="無法合併進度。已寫入的片段仍保留，下次開啟會嘗試復原。"
                    }
                }
                if !(error is CancellationError),self.error==nil { self.error=error.localizedDescription }
            }
        }
    }

    func previewSegment(_ id:UUID,cue:Cue,words:String) async throws -> String {
        guard nativePackReady else { throw NativeBlackBearError.packMissing }
        guard working==nil,activeCapture==nil,!nativeInstalling, let r=get(id),
              r.cues.contains(where:{$0.id==cue.id && $0.start==cue.start && $0.end==cue.end})
        else { throw LocalAudioError.busy }
        let span=cue.end-cue.start
        guard cue.start.isFinite,cue.start>=0,span>0,span<=6.4001
        else { throw NativeBlackBearError.incompatible("只可重轉 6.4 秒內的完整段落") }
        working=id; analysisID=id
        defer { working=nil; analysisID=nil }
        if playbackID==id { stopPlayback() }
        var options=NativeOptions()
        if let language=r.transcriptionSettings?.language ?? r.language,
           NativeOptions.languages.contains(where:{$0.0==language}) { options.language=language }
        options.taiwanMode=r.transcriptionSettings?.taiwanMode ?? r.captureProfile?.mode
        options.punctuation=r.transcriptionSettings?.punctuation ?? true
        options.hotwords=TermPreset.list(words).joined(separator:"、")
        let (task,prompt)=try options.route(includeSegmentHotwords:true)
        let url=audioFile(for:r)
        let pcm=try await Task.detached(priority:.userInitiated) {
            try await PhonePCM.samples(url,start:cue.start,end:min(cue.end,cue.start+6.4))
        }.value
        try Task.checkCancellation()
        let result=try await native.inference(pcm:pcm,task:task,prompt:prompt,maxTokens:112)
            .trimmingCharacters(in:.whitespacesAndNewlines)
        try Task.checkCancellation()
        guard !result.isEmpty,!["（沒有語音）","(沒有語音)","沒有語音"].contains(result)
        else { throw NativeBlackBearError.incompatible("這段沒有辨識到語音，原逐字稿沒有變更") }
        return result
    }

    /// Search actual sound, not the existing transcript. Metadata are not supplied to the QA model.
    func scanKeyword(_ id:UUID,term:String,start:Double,seconds:Double,
                     observe:@MainActor (AudioSearchProgress)->Void) async throws {
        let safe=String(NativeOptions.clean(term).trimmingCharacters(in:.whitespacesAndNewlines).prefix(48))
        guard !safe.isEmpty,!safe.contains("\n"),!safe.contains("\r") else {
            throw NativeBlackBearError.incompatible("請輸入一個人名、地名或詞")
        }
        guard nativePackReady else { throw NativeBlackBearError.packMissing }
        guard working==nil,activeCapture==nil,!nativeInstalling, let r=get(id) else { throw LocalAudioError.busy }
        working=id; analysisID=id
        defer { working=nil; analysisID=nil }
        let url=audioFile(for:r)
        let duration=try await AVURLAsset(url:url).load(.duration).seconds
        let windows=AudioSearchWindow.plan(start:start,seconds:seconds,duration:duration)
        guard let last=windows.last else { throw NativeBlackBearError.incompatible("起始時間不在可播放的錄音範圍") }
        let source=await Task.detached(priority:.userInitiated) { PhonePCM.Source(url) }.value
        var snapshot=AudioSearchProgress(requestedStart:start,requestedEnd:last.end,fileEnd:duration,total:windows.count)
        observe(snapshot)
        var options=NativeOptions()
        if let language=r.transcriptionSettings?.language ?? r.language,["zh","nan","auto"].contains(language) {
            options.language=language
        }
        let (task,instruction)=try options.route()
        // Never seed the transcript corroboration with the target term or a hotword list.
        let question="只根據這段原音，這段有沒有確實說到「"+safe+"」？只回答有、沒有或不確定。"
        for window in windows {
            try Task.checkCancellation()
            let pcm=try await source.samples(start:window.start,end:window.end)
            if !pcm.allSatisfy({ abs($0)<0.000001 }) {
                let answer=try await native.inference(pcm:pcm,task:"qa_speech",prompt:question,maxTokens:24)
                try Task.checkCancellation()
                switch AudioKeywordVerdict.parse(answer) {
                case .yes:
                    let check=try await native.inference(pcm:pcm,task:task,prompt:instruction,maxTokens:112)
                    try Task.checkCancellation()
                    let usable=check.isEmpty || ["（沒有語音）","(沒有語音)","沒有語音"].contains(check) ? nil : check
                    let corroborated=usable.map { TermPreset.appears(safe,in:$0) } ?? false
                    snapshot.evidence.append(AudioEvidence(interval:window,transcript:usable,
                                                           termInTranscript:corroborated))
                case .unclear: snapshot.unclear+=1
                case .no: break
                }
            } else {
                snapshot.unclear+=1
            }
            snapshot.checked+=1
            snapshot.scannedUntil=window.end
            observe(snapshot)
        }
    }

    func saveAudioEvidence(_ id:UUID,term:String,evidence:AudioEvidence)->Bool {
        guard working==nil,let r=get(id) else { return false }
        let title="原音尋詞：\(term)"
        if r.notes.contains(where:{$0.question==title && $0.sourceTime==evidence.interval.start && $0.sourceEnd==evidence.interval.end}) {
            return true
        }
        var updated=r
        let cue=r.cues.first { $0.start <= evidence.interval.start && evidence.interval.start < $0.end }
        let header=evidence.termInTranscript ? "BlackBear 問答與參考轉錄皆命中，請回聽確認。" : "BlackBear 原音問答候選，請回聽確認。"
        let transcript=evidence.transcript.map { "\n參考辨識：\($0)" } ?? ""
        updated.notes.append(Finding(question:title,answer:header+transcript,source:cue?.id,
                                    sourceTime:evidence.interval.start,sourceEnd:evidence.interval.end))
        do { try commit(updated); return true }
        catch { return false }
    }

    func nativeAnalyze(_ id: UUID, begin: Double, task: String, question: String, label: String) {
        guard nativePackReady else { error = NativeBlackBearError.packMissing.localizedDescription; return }
        guard working == nil && activeCapture == nil && !nativeInstalling else { error = LocalAudioError.busy.localizedDescription; return }
        guard let r = get(id) else { return }
        let url = audioFile(for:r)
        working = id
        analysisID = id
        progress = 0
        job = Task {
            defer { analysisID = nil; working = nil; job = nil }
            do {
                let dur = try await AVURLAsset(url:url).load(.duration).seconds
                guard begin.isFinite && dur.isFinite && begin >= 0 && begin+0.02 < dur else { throw NativeBlackBearError.unsupportedAudio }
                let pcm = try await PhonePCM.samples(url,start:begin,end:min(begin+6.4,dur))
                let answer: String
                if pcm.allSatisfy({ abs($0) < 0.00001 }) {
                    answer = "這段沒有可分析的聲音。未套用任何校對或判讀。"
                } else {
                    answer = try await native.inference(pcm:pcm,task:task,prompt:question,maxTokens:112)
                }
                try Task.checkCancellation()
                update(id) {
                    let cue = $0.cues.first { $0.start <= begin && begin < $0.end }
                    $0.notes.append(Finding(question:label,answer:answer,source:cue?.id,sourceTime:begin))
                }
            } catch { if !(error is CancellationError) { self.error = error.localizedDescription } }
        }
    }
    #if DEBUG
    /// Debug-only fixture runner. Never reads workspace recordings or sends data off device.
    func benchmarkNativeIfRequested() async {
        let args=ProcessInfo.processInfo.arguments
        guard args.contains("--blackbear-benchmark") else { return }
        let directory=URL.documentsDirectory.appendingPathComponent("BlackBearBenchmark",isDirectory:true)
        let input=directory.appendingPathComponent("plan.json")
        let output=directory.appendingPathComponent("result.json")
        struct Plan: Decodable {
            struct Test: Decodable { let id:String; let wav:String; let task:String; let prompt:String; let expected:String }
            let runID:String
            let pack:String
            let compute:String
            let repetitions:Int
            let cases:[Test]
        }
        struct Row: Codable {
            let id:String
            let repetition:Int
            let audioSeconds:Double
            let expected:String
            let thermal:Int
            let timing:PhoneBlackBear.InferenceTiming
        }
        struct Report: Codable {
            let id:String; let pack:String; let compute:String; let rows:[Row]; let appBuild:String
            let complete:Bool; let physicalDevice:Bool; let modelFingerprint:String?
            let deviceTag:String?; let fixtureFingerprint:String
        }
        let json=JSONEncoder()
        json.outputFormatting=[.prettyPrinted,.sortedKeys]
        do {
            let plan=try JSONDecoder().decode(Plan.self,from:Data(contentsOf:input))
            let allowed=[.all: "all", .cpuOnly: "cpu", .cpuAndGPU: "cpu+gpu", .cpuAndNeuralEngine: "cpu+ane"] as [MLComputeUnits:String]
            guard let unit=allowed.first(where: { $0.value==plan.compute })?.key,
                  plan.pack.range(of:#"^[A-Za-z0-9_-]{1,60}$"#,options:.regularExpression) != nil,
                  (2...10).contains(plan.repetitions),!plan.cases.isEmpty,plan.cases.count<=100,
                  Set(plan.cases.map(\.id)).count == plan.cases.count else {
                throw NativeBlackBearError.incompatible("benchmark plan")
            }
            let selected=plan.pack=="installed" ? (Self.bundledPackURL ?? Self.nativePackURL)
                : directory.appendingPathComponent(plan.pack,isDirectory:true)
            let card=BundledBlackBear.read(selected)
            let model=PhoneBlackBear(root:selected,bundledRoot:card == nil ? nil : selected,acousticCompute:unit)
            #if targetEnvironment(simulator)
            let physical=false
            #else
            let physical=true
            #endif
            func digestString(_ text:String)->String {
                SHA256.hash(data:Data(text.utf8)).map { String(format:"%02x",$0) }.joined()
            }
            // Vendor-scoped identifier, one-way hashed and only used in a local debug report.
            let deviceTag=UIDevice.current.identifierForVendor.map { digestString($0.uuidString) }
            var durations=[String:Double](), fixtures=[[String:String]]()
            for c in plan.cases {
                guard c.wav.range(of:#"^[A-Za-z0-9_-]{1,80}\.wav$"#,options:.regularExpression) != nil
                else { throw NativeBlackBearError.incompatible("benchmark fixture") }
                let wav=directory.appendingPathComponent(c.wav)
                let dur=try await AVURLAsset(url:wav).load(.duration).seconds
                guard dur.isFinite,dur>0,dur<=6.4 else { throw NativeBlackBearError.unsupportedAudio }
                durations[c.id]=dur
                let fingerprint=try await Task.detached(priority:.utility) { try BlackBearExchange.digest(wav) }.value
                fixtures.append(["id":c.id,"audio":fingerprint,"task":c.task,"prompt":c.prompt,"expected":c.expected])
            }
            let fixtureFingerprint=digestString(String(decoding:try json.encode(fixtures),as:UTF8.self))
            let appBuild=Bundle.main.object(forInfoDictionaryKey:"CFBundleVersion") as? String ?? "unknown"
            var rows=[Row]()
            for iteration in 0..<plan.repetitions {
                for c in plan.cases {
                    try Task.checkCancellation()
                    let wav=directory.appendingPathComponent(c.wav)
                    guard let dur=durations[c.id] else { throw NativeBlackBearError.unsupportedAudio }
                    let pcm=try await PhonePCM.samples(wav,start:0,end:dur)
                    let t=try await model.profile(pcm:pcm,task:c.task,prompt:c.prompt,maxTokens:96)
                    rows.append(Row(id:c.id,repetition:iteration,audioSeconds:dur,expected:c.expected,
                                    thermal:ProcessInfo.processInfo.thermalState.rawValue,timing:t))
                    try json.encode(Report(id:plan.runID,pack:plan.pack,compute:plan.compute,rows:rows,
                                           appBuild:appBuild,complete:false,physicalDevice:physical,
                                           modelFingerprint:card?.fingerprint,deviceTag:deviceTag,
                                           fixtureFingerprint:fixtureFingerprint)).write(to:output,options:.atomic)
                }
            }
            try json.encode(Report(id:plan.runID,pack:plan.pack,compute:plan.compute,rows:rows,
                                   appBuild:appBuild,complete:true,physicalDevice:physical,
                                   modelFingerprint:card?.fingerprint,deviceTag:deviceTag,
                                           fixtureFingerprint:fixtureFingerprint)).write(to:output,options:.atomic)
        } catch {
            let errorFile=directory.appendingPathComponent("error.json")
            try? JSONSerialization.data(withJSONObject:["error":error.localizedDescription]).write(to:errorFile,options:.atomic)
        }
    }

    func smokeNativeIfRequested() async {
        guard ProcessInfo.processInfo.arguments.contains("--blackbear-native-smoke") else { return }
        let docs = URL.documentsDirectory
        let audio = docs.appendingPathComponent("blackbear-test.wav")
        let output = docs.appendingPathComponent("blackbear-test-result.json")
        let state = docs.appendingPathComponent("blackbear-test-state.json")
        func mark(_ name: String) {
            if let info=try? JSONSerialization.data(withJSONObject:["phase":name]) {
                try? info.write(to:state,options:.atomic)
            }
        }
        mark("started")
        do {
            let dur = try await AVURLAsset(url:audio).load(.duration).seconds
            guard dur.isFinite && dur > 0 else { throw NativeBlackBearError.unsupportedAudio }
            let pcm = try await PhonePCM.samples(audio,start:0,end:min(dur,6.4))
            let t = Date()
            mark("model-load-and-transcription")
            let transcription = try await native.inference(pcm:pcm,task:"asr_zh",
                prompt:"請將這段語音逐字轉寫成文字。可能出現的詞：臺北車站。",maxTokens:96)
            mark("keyword-question")
            let positive = try await native.inference(pcm:pcm,task:"qa_speech",
                prompt:"這段音訊有沒有提到「臺北車站」？",maxTokens:24)
            let negative = try await native.inference(pcm:pcm,task:"qa_speech",
                prompt:"這段音訊有沒有提到「高雄市」？",maxTokens:24)
            mark("stream-prefix")
            let preview = try await native.inference(pcm:Array(pcm.prefix(30720)),task:"asr_zh",
                prompt:"（即時字幕）請寫出到目前為止聽到的內容。",maxTokens:64)
            let d = try JSONSerialization.data(withJSONObject:["transcript":transcription,
                "keyword":positive,"keywordAbsent":negative,"streamPrefix":preview,
                "seconds":Date().timeIntervalSince(t),"pcm":pcm.count,
                "appBuild":Bundle.main.object(forInfoDictionaryKey:"CFBundleVersion") as? String ?? "unknown",
                "modelSource":Self.bundledPackURL == nil ? "legacy" : "bundle"])
            try d.write(to:output,options:.atomic)
            mark("complete")
        } catch {
            try? JSONSerialization.data(withJSONObject:["error":error.localizedDescription]).write(to:output,options:.atomic)
            mark("error")
        }
    }
    #endif
    #endif

    func pauseTranscription() { job?.cancel() }

    func archiveTranscript(_ r: Recording) throws { if !r.cues.isEmpty { try store.writeRevision(r) } }
    func canRestore(_ id: UUID) -> Bool { store.revision(id) != nil }
    func restorePrevious(_ id: UUID) {
        guard activeCapture == nil, working == nil, let current = get(id),
              var old = store.revision(id), current.audio == old.audio else { return }
        do {
            old.title = current.title
            old.transcriptionRun=nil
            try commit(old)
            store.clearDeltas(id,run:current.transcriptionRun)
            try store.writeRevision(current)
        } catch { self.error = error.localizedDescription }
    }
    func audioFile(for recording: Recording) -> URL { store.audioURL(recording) }
    func get(_ id: UUID) -> Recording? { recordings.first { $0.id == id } }
    private func commit(_ r:Recording) throws {
        try store.write(r)
        publish(r)
    }
    private func publish(_ r:Recording) {
        if playbackID==r.id, indexedCueCount != r.cues.count {
            playbackIndex=PlaybackCueIndex(r.cues)
            indexedCueCount=r.cues.count
        }
        if let i=recordings.firstIndex(where:{$0.id==r.id}) { recordings[i]=r }
        else { recordings.insert(r,at:0) }
    }
    func update(_ id:UUID, _ change:(inout Recording)->Void) {
        guard var r=get(id) else { return }
        let previousRun=r.transcriptionRun
        change(&r)
        do {
            try commit(r)
            if previousRun != r.transcriptionRun { store.clearDeltas(id,run:previousRun) }
        } catch { self.error=error.localizedDescription }
    }
    func saveCue(_ id:UUID,original:Cue,replacement:Cue,allSpeakers:Bool) -> Bool {
        guard working != id, var r=get(id),let index=r.cues.firstIndex(where:{$0.id==original.id}),
              r.cues[index]==original,replacement.id==original.id,replacement.start==original.start,
              replacement.end==original.end else { return false }
        if allSpeakers,let speaker=original.speaker,!speaker.isEmpty {
            for i in r.cues.indices where r.cues[i].speaker==speaker { r.cues[i].speaker=replacement.speaker }
        }
        r.cues[index]=replacement
        do { try commit(r); return true } catch { return false }
    }

    func remove(_ id: UUID) {
        guard working != id, activeCapture != id, let r = get(id) else { return }
        if playbackID == id { stopPlayback() }
        do { try store.remove(r); recordings.removeAll { $0.id == id } }
        catch { self.error = error.localizedDescription }
    }
    func export(_ id: UUID, format: TranscriptFormat, useLivePreview: Bool = false) -> URL? {
        guard var r = get(id) else { return nil }
        if useLivePreview { r.cues = r.livePreviewCues ?? [] }
        guard !r.cues.isEmpty else { error = LocalAudioError.noDraft.localizedDescription; return nil }
        do {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let clean = String(r.title.map { "/\\:".contains($0) ? "-" : $0 }.prefix(80))
            let partial = useLivePreview ? "-即時字幕預覽" :
                ([Recording.Status.inProgress,.interrupted].contains(r.status) ? "-部分逐字稿" : "")
            let url=folder.appendingPathComponent((clean.isEmpty ? "逐字稿" : clean)+partial).appendingPathExtension(format.rawValue)
            try format.data(for: r).write(to: url, options: .atomic)
            return url
        } catch { self.error = error.localizedDescription; return nil }
    }

    func audioDuration(for recording: Recording) async -> Double {
        let duration = (try? await AVURLAsset(url: audioFile(for: recording)).load(.duration).seconds) ?? 0
        return duration.isFinite ? max(0, duration) : 0
    }

    func videoPlayer(for id: UUID) -> AVPlayer? { playbackID == id ? player : nil }
    func isPlaying(_ id: UUID) -> Bool { playbackID == id && !playbackPaused }

    private func openPlayer(_ r: Recording) throws -> AVPlayer {
        if playbackID == r.id, let player { return player }
        stopPlayback()
        try AVAudioSession.sharedInstance().setCategory(.playback,mode:.spokenAudio)
        try AVAudioSession.sharedInstance().setActive(true)
        let url=store.audioURL(r)
        guard FileManager.default.fileExists(atPath:url.path) else { throw LocalAudioError.noAudio }
        let created=AVPlayer(url:url)
        player=created
        playbackID=r.id
        return created
    }

    /// Pause, keeping the player and its position (a video stays on the paused frame with its subtitle).
    func pausePlayback() {
        guard let player else { return }
        playbackGeneration=UUID()
        seeking=false
        player.pause()
        playbackPaused=true
        endClock()
        let position=player.currentTime().seconds
        if position.isFinite { updatePlaybackPosition(position) }
    }

    /// Scrubbing while not playing: a video shows the chosen frame and subtitle without starting playback.
    func seekPaused(_ id: UUID, to time: Double) {
        guard activeCapture==nil, !isPlaying(id), let r=get(id), r.isVideo || (playbackID==id && player != nil) else { return }
        do {
            let player=try openPlayer(r)
            player.pause()
            playbackPaused=true
            playbackEnd=nil
            player.currentItem?.forwardPlaybackEndTime = .invalid
            playbackIndex=PlaybackCueIndex(r.cues)
            indexedCueCount=r.cues.count
            let duration=player.currentItem?.duration.seconds ?? 0
            let target=PlaybackTime.clamped(time,duration:duration)
            playbackGeneration=UUID()
            updatePlaybackPosition(target)
            player.seek(to:CMTime(seconds:target,preferredTimescale:600),toleranceBefore:.zero,toleranceAfter:.zero)
        } catch { stopPlayback(); self.error=error.localizedDescription }
    }

    func setPlaybackRate(_ rate:Float) {
        guard rate.isFinite else { return }
        desiredPlaybackRate=min(2,max(0.75,rate))
        if !seeking, let player { player.rate=desiredPlaybackRate }
    }

    func play(_ id:UUID, at time:Double=0, rate:Float=1, until end:Double?=nil) {
        guard activeCapture==nil, let r=get(id) else { return }
        do {
            let player=try openPlayer(r)
            playbackPaused=false
            playbackIndex=PlaybackCueIndex(r.cues)
            indexedCueCount=r.cues.count
            let duration=player.currentItem?.duration.seconds ?? 0
            let target=PlaybackTime.clamped(time,duration:duration)
            if let end, end.isFinite, end>target {
                let clamped=PlaybackTime.clamped(end,duration:duration)
                playbackEnd=clamped>target ? clamped : nil
            } else { playbackEnd=nil }
            player.currentItem?.forwardPlaybackEndTime=playbackEnd.map { CMTime(seconds:$0,preferredTimescale:600) } ?? .invalid
            let token=UUID()
            playbackGeneration=token
            seeking=true
            player.pause()
            setPlaybackRate(rate)
            updatePlaybackPosition(target)
            endClock()
            player.seek(to:CMTime(seconds:target,preferredTimescale:600),toleranceBefore:.zero,toleranceAfter:.zero) { [weak self] finished in
                Task { @MainActor in
                    guard let self,self.playbackGeneration==token else { return }
                    self.seeking=false
                    guard finished else { self.stopPlayback(); return }
                    self.player?.rate=self.desiredPlaybackRate
                    self.beginClock()
                }
            }
        } catch { stopPlayback(); self.error=error.localizedDescription }
    }

    private func updatePlaybackPosition(_ position:Double) {
        guard position.isFinite else { return }
        playbackPulse.position=position
        let cue=playbackIndex.cue(at:position)
        if playingCueID != cue { playingCueID=cue }
    }
    func stopPlayback() {
        guard let player else { return }
        playbackGeneration=UUID()
        seeking=false
        player.pause()
        self.player=nil
        playbackEnd=nil
        playbackID=nil
        playbackPaused=false
        if playingCueID != nil { playingCueID=nil }
        if activeCapture==nil {
            endClock()
            try? AVAudioSession.sharedInstance().setActive(false,options:.notifyOthersOnDeactivation)
        }
    }

    private func beginClock() {
        endClock()
        timer=Timer.scheduledTimer(withTimeInterval:0.25,repeats:true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                if let player=self.player,let item=player.currentItem {
                    let position=player.currentTime().seconds
                    self.updatePlaybackPosition(position)
                    if item.status == .failed {
                        self.error=item.error?.localizedDescription ?? LocalAudioError.unreadable.localizedDescription
                        self.stopPlayback()
                    } else {
                        let duration=item.duration.seconds
                        let cap=self.playbackEnd.map { duration.isFinite ? min($0,duration) : $0 } ?? duration
                        if cap.isFinite && cap>0 && position.isFinite && position>=cap-0.02 { self.stopPlayback() }
                    }
                } else if let position=self.liveCaptureID != nil ? (self.videoCapture?.duration ?? self.live.duration) : self.recorder?.currentTime,
                          position.isFinite {
                    self.timeline=position
                }
            }
        }
    }
    private func endClock() { timer?.invalidate(); timer = nil }
}

// MARK: - Apple Watch hand-off

struct WatchCorrection: Identifiable, Equatable {
    struct Item: Identifiable, Equatable {
        let id: UUID
        let start: Double
        let end: Double
        let before: String
        let after: String
    }
    /// The recording being corrected.
    let id: UUID
    /// The cues the correction was computed from; applying is refused if they changed meanwhile.
    let basis: [Cue]
    let items: [Item]
    var changed: Int { items.filter { $0.before != $0.after }.count }
}

extension WatchPacket {
    static func engineLabel(_ decoder: String) -> String {
        decoder == "ctc+3gram" ? "BlackBear Flash（Apple Watch・CTC＋3-gram）" : "BlackBear Flash（Apple Watch・CTC）"
    }
}

enum WatchImportError: LocalizedError {
    case corrupt
    var errorDescription: String? { "Apple Watch 傳來的錄音不完整，會等手錶重新傳送。" }
}

extension Workspace {
    /// Imports staged watch recordings once each (the packet id is the recording id), then acknowledges them.
    /// Safe to call at any time and from every inbox event; runs serially.
    func drainWatchInbox() {
        guard !drainingWatch else { watchDrainAgain = true; return }
        drainingWatch = true
        Task {
            defer {
                drainingWatch = false
                if watchDrainAgain { watchDrainAgain = false; drainWatchInbox() }
            }
            let staged = await Task.detached(priority: .utility) { WatchInbox.staged() }.value
            for item in staged {
                if get(item.packet.id) == nil {
                    do { try await importWatch(item.packet, audio: item.audio) }
                    catch {
                        // Not acknowledged: the watch keeps its copy and sends it again.
                        WatchInbox.discard(item)
                        if !(error is WatchImportError) { self.error = error.localizedDescription }
                        continue
                    }
                }
                if watchInbox?.acknowledge(item.packet.id) == true { WatchInbox.discard(item) }
            }
        }
    }

    /// Named by what was said, as a note is; the row already shows the date and that it came from the watch.
    static func watchTitle(_ text: String) -> String {
        let words = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !words.isEmpty else { return "Apple Watch 聽寫" }
        return words.count > 20 ? String(words.prefix(20)) + "…" : words
    }

    private func importWatch(_ header: WatchPacket, audio: URL) async throws {
        let digest = try await Task.detached(priority: .utility) { try WatchPacket.digest(audio) }.value
        guard digest == header.audioSHA256 else { throw WatchImportError.corrupt }
        // Version 2 (a dictation longer than 10.5 s) carries its transcript inside the WAV.
        var packet = header
        if header.transcriptInAudio {
            let transcript = await Task.detached(priority: .utility) { WatchWAV.transcript(in: audio) }.value
            guard let transcript, let full = header.with(transcript) else { throw WatchImportError.corrupt }
            packet = full
        }
        var r = Recording(id: packet.id, title: Self.watchTitle(packet.text),
                          audio: UUID().uuidString + ".wav", created: packet.created)
        r.cues = packet.segments.map { Cue(start: $0.start, end: $0.end, text: $0.text) }
        if r.cues.isEmpty && !packet.text.isEmpty {
            r.cues = [Cue(start: 0, end: min(packet.duration, 6.4), text: packet.text)]
        }
        r.status = r.cues.isEmpty ? .noSpeech : .complete
        r.progressSeconds = packet.duration
        r.engine = WatchPacket.engineLabel(packet.decoder)
        r.language = "zh"
        r.watch = WatchOrigin(decoder: packet.decoder, watchText: packet.text, greedyText: packet.greedyText)
        let destination = store.audioURL(r)
        let strip = packet.transcriptInAudio
        try await Task.detached(priority: .utility) {
            try FileManager.default.copyItem(at: audio, to: destination)
            // The phone keeps a plain WAV; the transcript is in the recording itself now.
            if strip {
                do { try WatchWAV.stripTranscript(destination) }
                catch { try? FileManager.default.removeItem(at: destination); throw error }
            }
        }.value
        guard get(packet.id) == nil else { try? FileManager.default.removeItem(at: destination); return }
        do { try commit(r) } catch { try? FileManager.default.removeItem(at: destination); throw error }
    }

    #if canImport(MLX)
    /// Re-reads each watch segment (at most 6.4 s) with the full BlackBear model's correction task and
    /// prepares a preview. Nothing is written until `applyWatchCorrection`.
    func correctWatchDraft(_ id: UUID) {
        guard nativePackReady else { error = NativeBlackBearError.packMissing.localizedDescription; return }
        guard working == nil && activeCapture == nil && !nativeInstalling else { error = LocalAudioError.busy.localizedDescription; return }
        guard let r = get(id), !r.cues.isEmpty else { return }
        let url = audioFile(for: r)
        working = id
        analysisID = id
        progress = 0
        job = Task {
            defer { analysisID = nil; working = nil; job = nil }
            do {
                let duration = try await AVURLAsset(url: url).load(.duration).seconds
                guard duration.isFinite && duration > 0 else { throw NativeBlackBearError.unsupportedAudio }
                var items: [WatchCorrection.Item] = []
                for (i, cue) in r.cues.enumerated() {
                    try Task.checkCancellation()
                    let start = max(0, cue.start - 0.15)
                    let end = min(duration, cue.end + 0.35, start + 6.4)
                    var after = cue.text
                    if end - start > 0.1 && !cue.text.isEmpty {
                        let pcm = try await PhonePCM.samples(url, start: start, end: end)
                        if !pcm.allSatisfy({ abs($0) < 0.00001 }) {
                            let answer = try await native.inference(pcm: pcm, task: "correct",
                                prompt: "請依據音訊校正這份草稿：" + NativeOptions.clean(cue.text), maxTokens: 112)
                            let cleaned = NativeOptions.clean(answer).trimmingCharacters(in: .whitespacesAndNewlines)
                            if !cleaned.isEmpty && cleaned != "（沒有語音）" { after = cleaned }
                        }
                    }
                    items.append(.init(id: cue.id, start: cue.start, end: cue.end, before: cue.text, after: after))
                    progress = Double(i + 1) / Double(r.cues.count)
                }
                try Task.checkCancellation()
                watchCorrection = WatchCorrection(id: id, basis: r.cues, items: items)
            } catch { if !(error is CancellationError) { self.error = error.localizedDescription } }
        }
    }
    #endif

    func applyWatchCorrection() {
        guard let correction = watchCorrection else { return }
        watchCorrection = nil
        guard working == nil, var r = get(correction.id), r.cues == correction.basis else {
            error = "逐字稿在校正期間有變動，未套用修正。"
            return
        }
        do {
            try archiveTranscript(r)
            for item in correction.items {
                if let i = r.cues.firstIndex(where: { $0.id == item.id }) { r.cues[i].text = item.after }
            }
            r.engine = WatchPacket.engineLabel(r.watch?.decoder ?? "ctc") + "＋BlackBear-ASR 校正"
            r.watch?.corrected = true
            try commit(r)
        } catch { self.error = error.localizedDescription }
    }
}
