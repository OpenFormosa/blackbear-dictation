import SwiftUI
import UniformTypeIdentifiers
import Foundation
import AVFoundation

typealias LocalState<Value> = SwiftUI.State<Value>

@main
struct BlackBearLocalApp: App {
    @StateObject private var workspace = Workspace()
    var body: some Scene {
        WindowGroup {
            Home().environmentObject(workspace)
            #if canImport(MLX) && DEBUG
                .task {
                    await workspace.benchmarkNativeIfRequested()
                    await workspace.smokeNativeIfRequested()
                }
            #endif
        }
    }
}

/// A short confirmation that floats over the page (copying has no other visible result).
private struct Notice: Equatable {
    var id = UUID()
    var text: String
}

struct Home: View {
    @EnvironmentObject private var w: Workspace
    @Environment(\.scenePhase) private var phase
    @LocalState private var route: [UUID] = []
    @LocalState private var query = ""
    @LocalState private var importing = false
    @LocalState private var showingPrivacy = false
    #if canImport(MLX)
    private enum CaptureSetup: String, Identifiable {
        case plain, audio, video
        var id: String { rawValue }
    }
    @LocalState private var captureSetup: CaptureSetup?
    @LocalState private var pendingCapture: (() -> Void)?
    #endif
    private func cameraAngle(for orientation: UIInterfaceOrientation, front: Bool) -> CGFloat {
        switch orientation {
        case .landscapeLeft: return front ? 180 : 0
        case .landscapeRight: return front ? 0 : 180
        case .portraitUpsideDown: return 270
        default: return 90
        }
    }
    private var captionLabel:String {
        #if canImport(MLX)
        return w.nativePackReady ? "台語字幕・華語中英混講" : "請先安裝 BlackBear 模型"
        #else
        return "需要 BlackBear 原生組建"
        #endif
    }
    var body: some View {
        NavigationStack(path: $route) {
            ProductHomeSurface(query:query,open:{ route=[$0] },record:{ captions in
                if !captions {
                    #if canImport(MLX)
                    captureSetup = .plain
                    #else
                    Task { if let id=await w.record() { route.append(id) } }
                    #endif
                } else {
                    #if canImport(MLX)
                    if w.nativePackReady { captureSetup = .audio }
                    else { showingPrivacy = true }
                    #else
                    showingPrivacy = true
                    #endif
                }
            }, video: {
                #if canImport(MLX)
                if w.nativePackReady { captureSetup = .video }
                else { showingPrivacy = true }
                #else
                showingPrivacy = true
                #endif
            }, importMedia:{ importing=true },captionEngineLabel:captionLabel)
            #if canImport(MLX)
            .sheet(item: $captureSetup, onDismiss: {
                let start = pendingCapture
                pendingCapture = nil
                start?()
            }) { setup in
                let video = setup == .video
                BlackBearLiveSetup(video: video, plain: setup == .plain) { profile, front, preferredInput in
                    let scene = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
                        .first { $0.activationState == .foregroundActive }
                    let angle = cameraAngle(for: scene?.interfaceOrientation ?? .portrait, front: front)
                    pendingCapture = {
                        Task {
                            if video, let profile {
                                var preparingID: UUID?
                                let id = await w.recordVideo(profile: profile, front: front, angle: angle, preferredInput: preferredInput) { id in
                                    preparingID = id
                                    route.append(id)
                                }
                                if id == nil, let preparingID, w.get(preparingID) == nil, route.last == preparingID {
                                    route.removeLast()
                                }
                            } else if let id = await w.record(profile: profile, preferredInput: preferredInput) {
                                route.append(id)
                            }
                        }
                    }
                }
            }
            #endif
            .navigationTitle("黑熊聽寫")
            .searchable(text: $query, prompt: "找錄音或逐字稿")
            .toolbar { ToolbarItem(placement: .topBarTrailing) {
                Button("引擎與隱私", systemImage: "shield.lefthalf.filled") { showingPrivacy = true }
            } }
            .navigationDestination(for: UUID.self) { RecordingView(id: $0) }
            .fileImporter(isPresented: $importing, allowedContentTypes: [.audio, .movie, .audiovisualContent]) { result in
                switch result {
                case .success(let url): Task { if let id = await w.importFile(url) { route.append(id) } }
                case .failure(let error): w.error = error.localizedDescription
                }
            }
            .sheet(isPresented: $showingPrivacy) { PrivacyView() }
        }
        #if DEBUG && targetEnvironment(simulator)
        .task {
            let env = ProcessInfo.processInfo.environment
            if ["1", "video"].contains(env["BLACKBEAR_LIVE_UI_FIXTURE"] ?? ""), let id = w.liveCaptureID {
                route = [id]
            } else if env["BLACKBEAR_UI_FIXTURE"] == "1" {
                // Screenshot tours run where nothing can tap (simctl): open a recording or a sheet directly.
                if let title = env["BLACKBEAR_UI_OPEN"], let item = w.recordings.first(where: { $0.title.hasPrefix(title) }) {
                    route = [item.id]
                }
                if let text = env["BLACKBEAR_UI_QUERY"] { query = text }
                switch env["BLACKBEAR_UI_HOME_SHEET"] {
                case "privacy", "policy": showingPrivacy = true
                case "import": importing = true
                #if canImport(MLX)
                case "live": captureSetup = .audio
                case "video": captureSetup = .video
                case "plain": captureSetup = .plain
                #endif
                default: break
                }
            }
        }
        #endif
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.willResignActiveNotification)) { _ in
            w.suspendMetalForInactiveScene()
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) {
            w.audioInterruption($0)
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) {
            w.captureRouteChanged($0)
        }
        .onChange(of: phase) { _, p in
            if p == .background { w.enterBackground() }
            if p == .active { w.returnToForeground() }
        }
        // Felt, not only seen: filming often happens without looking at the screen.
        .sensoryFeedback(trigger: w.captureRunning) { old, new in
            old == new ? nil : (new ? .start : .stop)
        }
        .alert(w.errorNeedsSettings ? "需要權限" : "無法完成",
               isPresented: Binding(get: { w.error != nil }, set: { if !$0 { w.error = nil } })) {
            if w.errorNeedsSettings {
                Button("前往設定") {
                    w.error = nil
                    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                }
                Button("取消", role: .cancel) { w.error = nil }
            } else {
                Button("好") { w.error = nil }
            }
        } message: { Text(w.error ?? "") }
        .tint(BearPalette.action)
    }
}

struct RecordingView: View {
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @AppStorage("playback.rate") private var playbackRate = 1.0
    @LocalState private var duration = 0.0
    @LocalState private var currentReview: UUID?
    @LocalState private var showEngine = false
    @LocalState private var showExport = false
    let id: UUID
    @EnvironmentObject private var w: Workspace
    @Environment(\.dismiss) private var dismiss
    @LocalState private var sharing: ShareFile?
    @LocalState private var editing: Cue?
    @LocalState private var replayAfterEdit: Cue?
    @LocalState private var previewingCueID: UUID?
    @LocalState private var showTerms=false
    @AppStorage("blackbear.live.largeText") private var largeCaption=false
    @LocalState private var rename = false
    @LocalState private var proposed = ""
    @LocalState private var reviewingOnly = false
    @LocalState private var filter = ""
    @LocalState private var deleting = false
    @LocalState private var confirmExchange = false
    @LocalState private var loadingExchange = false
    @LocalState private var restore = false
    @LocalState private var notice: Notice?
    #if canImport(MLX)
    private struct AnalysisRequest: Identifiable { let id = UUID(); let start: Double; let draft: String }
    private struct AudioSearchRequest: Identifiable { let id = UUID(); let start: Double; let term: String }
    @LocalState private var showNativeOptions = false
    @LocalState private var analysis: AnalysisRequest?
    @LocalState private var audioSearch: AudioSearchRequest?
    #endif
    var body: some View {
        Group {
            if let r = w.get(id) {
                Group {
                    if w.activeCapture == id && w.liveCaptureID == id {
                        LiveTranscriptScreen(elapsed: w.timeline,
                            mode: r.captureProfile?.mode.title ?? "BlackBear 裝置端",
                            feed: w.liveTranscript, largeText: $largeCaption,
                            camera: w.videoCapture, showsCamera: r.isVideo, cameraAngle: w.videoAngle, starting: w.videoStarting, finishing: w.videoFinalizing, backgroundGap: w.liveWentToBackground,
                            stop: { w.stopCapture() })
                        .safeAreaInset(edge: .top, spacing: 0) {
                            if let mic = w.captureMicrophone {
                                Label(mic.name, systemImage: "mic")
                                    .font(.caption).foregroundStyle(.secondary)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(.horizontal, 16).padding(.vertical, 6)
                                    .background(BearPalette.paper)
                                    .accessibilityLabel("正在使用：" + mic.name)
                            }
                        }
                    } else {
                ScrollViewReader { proxy in
                List {
                    if w.activeCapture == id {
                        Section {
                            ProductCapturePanel(elapsed: w.timeline, stop: { w.stopCapture() })
                            if let mic = w.captureMicrophone {
                                Label(mic.name, systemImage: "mic").font(.caption)
                                    .accessibilityLabel("正在使用：" + mic.name)
                            }
                        }
                    } else {
                        if r.isVideo {
                            Section {
                                RecordedVideoPanel(url: w.audioFile(for: r), player: w.videoPlayer(for: id),
                                    clock: w.playbackPulse, cues: r.searchableCues, play: { w.play(id, rate: Float(playbackRate)) })
                                    .listRowInsets(EdgeInsets())
                            }
                        }
                        Section {
                            VStack(alignment: .leading, spacing: 8) {
                                Label(w.analysisID == id ? "分析原音中" : r.statusLabel,
                                      systemImage: w.analysisID == id ? "sparkle.magnifyingglass" : statusIcon(r.status))
                                    .font(.headline).accessibilityIdentifier("transcript.status")
                                Text(r.created.formatted(date: .abbreviated, time: .shortened))
                                    .font(.subheadline).foregroundStyle(.secondary)
                                if let output=r.taiwanOutputNote {
                                    Label(output,systemImage:"captions.bubble").font(.subheadline)
                                }
                                Text(statusDescription(r)).font(.footnote).foregroundStyle(.secondary)
                            }
                            .padding(.vertical, 6)
                            if w.analysisID == id {
                                ProgressView("BlackBear 正在聽選定片段")
                                Button("取消分析", systemImage: "xmark") { w.pauseTranscription() }
                            } else if w.working == id {
                                ProgressView(value: w.progress) {
                                    Text("已儲存至 " + Clock.short(r.progressSeconds))
                                }
                                Button("暫停並保留進度", systemImage: "pause") { w.pauseTranscription() }
                            } else {
                                #if canImport(MLX)
                                if !w.nativePackReady {
                                    Button("設定 BlackBear 模型", systemImage: "arrow.down.circle") { showEngine = true }
                                } else if r.status != .complete {
                                    Button(r.status == .noSpeech ? "重新轉錄" : (r.progressSeconds > 0 ? "繼續轉錄" : (r.livePreviewHadBackgroundGap == true ? "轉錄完整錄音" : "開始轉錄")),
                                           systemImage:"waveform.badge.magnifyingglass") {
                                        if w.canResumeDirectly(r) { w.resumeBlackBear(r) }
                                        else { showNativeOptions=true }
                                    }
                                        .disabled(w.working != nil || w.activeCapture != nil || w.nativeInstalling)
                                        .accessibilityIdentifier("transcript.start")
                                }
                                #endif
                            }
                        }
                    }
                    if let origin = r.watch, w.activeCapture != id {
                        WatchDraftSection(id: id, origin: origin, hasCues: !r.cues.isEmpty)
                    }
                    if r.status != .noSpeech && r.cues.isEmpty, let preview = r.livePreviewCues, !preview.isEmpty {
                        Section(r.isVideo ? "錄影時的即時字幕" : "錄音時的即時字幕") {
                            ForEach(preview) { cue in
                                Button {
                                    w.play(id, at: cue.start, rate: Float(playbackRate))
                                } label: {
                                    ScriptCueBlock(text: cue.text, start: cue.start, speaker: cue.speaker)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    #if canImport(MLX)
                    if r.cues.isEmpty && w.activeCapture != id && w.nativePackReady {
                        Section {
                            Button("在原音找關鍵字",systemImage:"ear") { openAudioSearch() }
                                .disabled(w.working != nil || w.activeCapture != nil || w.nativeInstalling)
                                .accessibilityIdentifier("audioSearch.open")
                        } footer: {
                            Text("不用先做逐字稿。把人名或地名交給 BlackBear 聽，再回到候選片段核對。")
                        }
                    }
                    #endif
                    if !r.cues.isEmpty {
                        let shown = r.reviewCues(matching: filter, flaggedOnly: reviewingOnly)
                        Section {
                            HStack(spacing: 8) {
                                Image(systemName: "magnifyingglass")
                                    .foregroundStyle(.secondary)
                                    .accessibilityHidden(true)
                                TextField("搜尋文字或發言人", text: $filter, prompt: Text("搜尋文字或發言人"))
                                    .autocorrectionDisabled()
                                    .submitLabel(.search)
                                    .accessibilityIdentifier("review.search")
                                if !filter.isEmpty {
                                    Button("清除搜尋", systemImage: "xmark.circle.fill") { filter = "" }
                                        .labelStyle(.iconOnly)
                                        .foregroundStyle(.secondary)
                                        .buttonStyle(.borderless)
                                }
                            }
                            // "待校對 0" and a disabled "下一個" say nothing; the row returns once a segment is flagged.
                            if reviewingOnly || r.cues.contains(where: \.flagged) {
                                // At accessibility sizes the side-by-side row wrapped and clipped "下一個待校對".
                                if dynamicTypeSize.isAccessibilitySize {
                                    VStack(alignment: .leading) { reviewToggle(r); nextFlag(in: shown, proxy: proxy) }
                                } else {
                                    ViewThatFits(in: .horizontal) {
                                        HStack { reviewToggle(r); Spacer(); nextFlag(in: shown, proxy: proxy) }
                                        VStack(alignment: .leading) { reviewToggle(r); nextFlag(in: shown, proxy: proxy) }
                                    }
                                }
                            }
                            if let playing=w.playingCueID, w.playbackID==id, shown.contains(where:{$0.id==playing}) {
                                Button("回到正在播放的段落",systemImage:"location") {
                                    proxy.scrollTo(playing,anchor:.center)
                                }.font(.subheadline).buttonStyle(.borderless)
                            }
                            if !TermPreset.list(r.glossary).isEmpty {
                                DisclosureGroup("核對台灣專名",isExpanded:$showTerms) {
                                    if showTerms {
                                        ForEach(r.termHitCounts()) { item in
                                            Button {
                                                reviewingOnly=false
                                                filter=item.term
                                            } label: {
                                                LabeledContent(item.term,value:item.count>0 ? "\(item.count) 段" : "稿內未出現")
                                            }
                                            .buttonStyle(.borderless)
                                            .accessibilityLabel(item.term)
                                            .accessibilityValue(item.count>0 ? "\(item.count) 段" : "稿內未出現")
                                            .accessibilityIdentifier("term.audit."+item.term)
                                        }
                                        Text("只比對逐字稿文字。未出現不代表原音沒說，請回聽確認。")
                                            .font(.caption).foregroundStyle(.secondary)
                                    }
                                }
                            }
                            if shown.isEmpty {
                                Label(reviewingOnly && filter.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                      ? "沒有待校對片段" : "找不到符合的段落", systemImage: "text.magnifyingglass")
                                    .font(.subheadline).foregroundStyle(.secondary)
                                #if canImport(MLX)
                                let term = filter.trimmingCharacters(in: .whitespacesAndNewlines)
                                if !term.isEmpty && !reviewingOnly && w.nativePackReady {
                                    // Not in the transcript is not "not said": the audio can still be asked.
                                    Button("在原音找「\(term)」", systemImage: "ear") { openAudioSearch(term: term, from: 0) }
                                        .disabled(w.working != nil || w.activeCapture != nil || w.nativeInstalling)
                                        .accessibilityIdentifier("audioSearch.fromFilter")
                                }
                                #endif
                            }
                            ForEach(shown) { c in
                                ProductCueRow(cue:c,isPlaying:w.isPlaying(id) && w.playingCueID==c.id,
                                    canEdit:w.working != id,play:{play(c.start)},edit:{
                                        if w.playbackID==id { w.stopPlayback() }
                                        previewingCueID=nil
                                        editing=c
                                    },
                                    isReviewTarget:currentReview == c.id)
                                    .contextMenu {
                                        Button(c.flagged ? "標記為已校對" : "標記待校對", systemImage: c.flagged ? "checkmark" : "flag") {
                                            w.update(id) { rec in
                                                if let index = rec.cues.firstIndex(where: { $0.id == c.id }) { rec.cues[index].flagged.toggle() }
                                            }
                                        }.disabled(w.working == id)
                                        #if canImport(MLX)
                                        Button("用 BlackBear 分析這段",systemImage:"sparkle.magnifyingglass") {
                                            analysis = AnalysisRequest(start: c.start, draft: c.text)
                                        }.disabled(!w.nativePackReady || w.working != nil || w.activeCapture != nil)
                                        #endif
                                    }
                                    .id(c.id)
                            }
                        } header: { Text("逐字稿") }
                    }
                    if !r.notes.isEmpty {
                        Section("BlackBear 音訊問答・請核對原音") {
                            ForEach(r.notes) { n in
                                VStack(alignment: .leading, spacing: 5) {
                                    Text(n.question).font(.headline)
                                    Text(n.answer)
                                    if let start = n.sourceTime ?? r.cues.first(where: { $0.id == n.source })?.start {
                                        Button("回聽來源") {
                                            if let end=n.sourceEnd { w.play(id,at:start,rate:Float(playbackRate),until:end) }
                                            else { play(start) }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                .scrollDismissesKeyboard(.interactively)
                #if DEBUG && targetEnvironment(simulator)
                .task {
                    guard ProcessInfo.processInfo.environment["BLACKBEAR_UI_SCROLL"] == "end", let last = r.cues.last?.id else { return }
                    try? await Task.sleep(for: .milliseconds(500))
                    proxy.scrollTo(last, anchor: .bottom)
                }
                #endif
                }
                    }
                }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if w.activeCapture != id {
                        ProductPlaybackDock(clock:w.playbackPulse,isPlaying:w.isPlaying(id),duration:duration,
                            play:{ w.play(id, at:$0, rate:$1) },pause:{ w.pausePlayback() },
                            setRate:{ if w.playbackID == id { w.setPlaybackRate($0) } },
                            seekWhilePaused:{ w.seekPaused(id, to:$0) })
                    }
                }
                .task(id: w.activeCapture == id) {
                    if w.activeCapture != id { duration = await w.audioDuration(for:r) }
                }
                .onDisappear {
                    if w.playbackID == id { w.stopPlayback() }
                }
                .navigationTitle(r.title).navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItemGroup(placement: .topBarTrailing) {
                        if w.activeCapture != id && (w.working != id || !r.cues.isEmpty) {
                            Button(r.status == .inProgress || r.status == .interrupted ? "匯出已儲存片段" : "分享與匯出",
                                   systemImage:"square.and.arrow.up") { showExport=true }
                                .accessibilityIdentifier("transcript.export")
                        }
                        Menu {
                            #if canImport(MLX)
                            if w.activeCapture == nil && w.working == nil && w.nativePackReady {
                                Section {
                                    Button("轉錄設定", systemImage:"slider.horizontal.3") { showNativeOptions = true }
                                    Button("分析一段錄音",systemImage:"sparkle.magnifyingglass") {
                                        analysis = AnalysisRequest(start: w.playbackID == id ? w.playbackPulse.position : 0, draft: "")
                                    }
                                    Button("在原音找關鍵字",systemImage:"ear") { openAudioSearch() }
                                        .disabled(w.nativeInstalling)
                                        .accessibilityIdentifier("audioSearch.menu")
                                }
                            }
                            #endif
                            Section {
                                Button("重新命名", systemImage: "pencil") { proposed = r.title; rename = true }
                                if w.activeCapture != id && w.working != id && w.canRestore(id) {
                                    Button("還原上一版逐字稿", systemImage: "arrow.uturn.backward") { restore = true }
                                }
                            }
                            if w.activeCapture != id && w.working != id {
                                Section {
                                    Button("匯入 BlackBear 結果檔（JSON）", systemImage: "square.and.arrow.down") {
                                        if r.cues.isEmpty { loadingExchange = true } else { confirmExchange = true }
                                    }
                                }
                                Section {
                                    Button(r.isVideo ? "刪除影片和逐字稿" : "刪除錄音和逐字稿", systemImage: "trash", role: .destructive) { deleting = true }
                                }
                            }
                        } label: { Image(systemName: "ellipsis.circle").accessibilityLabel("錄音選項") }
                    }
                }
            } else { ContentUnavailableView("錄音不存在", systemImage: "waveform") }
        }
        .overlay(alignment: .top) {
            if let notice {
                Label(notice.text, systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .background(.regularMaterial, in: Capsule())
                    .shadow(color: .black.opacity(0.12), radius: 8, y: 2)
                    .padding(.top, 8)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .accessibilityHidden(true)
                    .id(notice.id)
            }
        }
        .animation(.snappy, value: notice)
        .sensoryFeedback(.success, trigger: notice) { _, new in new != nil }
        .task(id: notice) {
            guard notice != nil else { return }
            try? await Task.sleep(for: .seconds(1.8))
            if !Task.isCancelled { notice = nil }
        }
        .onChange(of: filter) { _, _ in currentReview = nil }
        #if DEBUG && targetEnvironment(simulator)
        .task { await openTourSheet() }
        #endif
        .sheet(item: $sharing) { ShareSheet(url: $0.url) }
        .sheet(isPresented: $showEngine) { PrivacyView() }
        .sheet(item: Binding(get: { w.watchCorrection?.id == id ? w.watchCorrection : nil },
                             set: { if $0 == nil { w.watchCorrection = nil } })) { WatchCorrectionSheet(correction: $0) }
        .confirmationDialog(w.get(id).map { [Recording.Status.inProgress,.interrupted].contains($0.status) } == true
                            ? "僅匯出已儲存片段" : "分享與匯出",isPresented:$showExport,titleVisibility:.visible) {
            if let r = w.get(id), !r.cues.isEmpty {
                Button("複製逐字稿") { copy(r.cues.map(\.display).joined(separator:"\n"), note: "已複製逐字稿") }
                ForEach(TranscriptFormat.allCases, id: \.self) { format in
                    Button(format.exportTitle) {
                        if let url = w.export(id, format:format) { sharing = ShareFile(url:url) }
                    }
                }
            }
            if let r = w.get(id), r.cues.isEmpty, let preview = r.livePreviewCues, !preview.isEmpty {
                Button("複製即時逐字稿") { copy(preview.map(\.display).joined(separator: "\n"), note: "已複製即時逐字稿") }
                Button("即時字幕預覽（SRT）") {
                    if let url = w.export(id, format: .srt, useLivePreview: true) { sharing = ShareFile(url: url) }
                }
            }
            Button("分享原始音訊或影片") {
                if let url = w.audioForSharing(id) { sharing = ShareFile(url:url) }
            }
        }
        #if canImport(MLX)
        .sheet(isPresented:$showNativeOptions) { BlackBearOptions(id:id) }
        .sheet(item:$audioSearch) { request in
            BlackBearAudioSearch(recordingID:id,initialStart:request.start,initialTerm:request.term) { item in
                w.play(id,at:item.interval.start,rate:Float(playbackRate),until:item.interval.end)
            }
        }
        .sheet(item:$analysis) { request in
            BlackBearAnalysisOptions(id:id,initialTime:request.start,initialDraft:request.draft)
        }
        #endif
        .sheet(item:$editing,onDismiss:{
            if previewingCueID != nil, w.playbackID==id { w.stopPlayback() }
            previewingCueID=nil
            if let c=replayAfterEdit {
                replayAfterEdit=nil
                playClip(c)
            }
        }) { c in
            EditCue(cue:c,recordingID:id,hasOriginalSpeaker:!(c.speaker ?? "").isEmpty,
                    isPreviewPlaying:previewingCueID==c.id && w.isPlaying(id),
                    replay:{
                        if previewingCueID==c.id && w.isPlaying(id) { w.stopPlayback() }
                        else { previewingCueID=c.id; playClip(c) }
                    },
                    save:{ replacement,applyAll,listen in
                        guard w.saveCue(id,original:c,replacement:replacement,allSpeakers:applyAll) else { return false }
                        if listen { replayAfterEdit=replacement }
                        return true
                    })
        }
        .alert("重新命名", isPresented: $rename) {
            TextField("名稱", text: $proposed)
            Button("取消", role: .cancel) {}
            Button("儲存") {
                let s = proposed.trimmingCharacters(in: .whitespacesAndNewlines)
                if !s.isEmpty { w.update(id) { $0.title = s } }
            }
            .disabled(proposed.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .confirmationDialog(w.get(id)?.isVideo == true ? "要刪除影片和逐字稿？" : "要刪除錄音和逐字稿？", isPresented: $deleting, titleVisibility: .visible) {
            Button("刪除", role: .destructive) { w.remove(id); if w.get(id) == nil { dismiss() } }
        } message: { Text("原音和校對結果都會移除，無法復原。") }
        .confirmationDialog("還原上一版逐字稿？", isPresented: $restore, titleVisibility: .visible) {
            Button("還原") { w.restorePrevious(id) }
        }
        .confirmationDialog("匯入 BlackBear 結果檔？", isPresented: $confirmExchange, titleVisibility: .visible) {
            Button("選擇 JSON 檔") { loadingExchange = true }
        } message: {
            Text("用另一台裝置上 BlackBear 處理好的結果更新這份逐字稿。整份結果會取代目前的逐字稿，局部結果只取代對應時段；目前的版本可從「還原上一版逐字稿」取回。")
        }
        .fileImporter(isPresented: $loadingExchange, allowedContentTypes: [.json]) { result in
            switch result {
            case .success(let url): Task { await w.importExchange(id, url: url) }
            case .failure(let e): w.error = e.localizedDescription
            }
        }
    }
    #if DEBUG && targetEnvironment(simulator)
    /// Screenshot tours (simctl cannot tap): BLACKBEAR_UI_SHEET opens one sheet or dialog of this page.
    private func openTourSheet() async {
        let env = ProcessInfo.processInfo.environment
        guard env["BLACKBEAR_UI_FIXTURE"] == "1", let sheet = env["BLACKBEAR_UI_SHEET"], let r = w.get(id) else { return }
        try? await Task.sleep(for: .milliseconds(700))
        switch sheet {
        case "export": showExport = true
        case "rename": proposed = r.title; rename = true
        case "delete": deleting = true
        case "exchange": confirmExchange = true
        case "engine": showEngine = true
        case "edit": editing = r.cues.first(where: \.flagged) ?? r.cues.first
        case "review": reviewingOnly = true
        case "filter": filter = env["BLACKBEAR_UI_QUERY"] ?? "老街"
        #if canImport(MLX)
        case "options": showNativeOptions = true
        case "analysis":
            let flagged = r.cues.first(where: \.flagged)
            analysis = AnalysisRequest(start: flagged?.start ?? 0, draft: flagged?.text ?? "")
        case "audioSearch": openAudioSearch()
        case "filterMiss": filter = "鹿港"
        #endif
        case "copied": copy("", note: "已複製逐字稿")
        default: break
        }
    }
    #endif
    private func play(_ seconds: Double) { w.play(id, at: seconds, rate: Float(playbackRate)) }
    private func playClip(_ c:Cue) { w.play(id,at:c.start,rate:Float(playbackRate),until:c.end) }
    private func copy(_ text: String, note: String) {
        if !text.isEmpty { UIPasteboard.general.string = text }
        notice = Notice(text: note)
        UIAccessibility.post(notification: .announcement, argument: note)
    }
    #if canImport(MLX)
    /// From where the audio is playing, unless the caller names a start.
    private func openAudioSearch(term: String = "", from start: Double? = nil) {
        audioSearch = AudioSearchRequest(start: start ?? (w.playbackID == id ? w.playbackPulse.position : 0), term: term)
    }
    #endif

    private func statusDescription(_ r: Recording) -> String {
        if w.analysisID == id { return "分析結果會附在這份錄音，不會改動逐字稿。" }
        if w.working == id { return "目前在前景用 BlackBear 轉錄，可暫停後再繼續。" }
        if r.livePreviewHadBackgroundGap == true, r.progressSeconds == 0, r.status != .complete, r.status != .noSpeech {
            return "已保留錄到的原音。若即時台詞沒包含背景時段，可轉錄完整錄音。"
        }
        switch r.status {
        case .recording, .new: return "原始音訊已保留。用 BlackBear 在這台裝置上建立逐字稿。"
        case .inProgress, .interrupted:
            if r.captureCutShort {
                return (r.isVideo ? "錄影" : "錄音") + "提早結束，已保留中斷前的內容。可以直接轉錄。"
            }
            if r.progressSeconds>0 {
                let stamp="已保留至 " + Clock.short(r.progressSeconds)
                #if canImport(MLX)
                return stamp + (w.canResumeDirectly(r) ? "，續轉會從這裡接上。" : "。續轉前請確認模型與設定。")
                #else
                return stamp + "。"
                #endif
            }
            return "原始音訊已保留，還沒有完成的片段。"

        case .complete: return "點時間戳回聽，點文字即可編輯。"
        case .noSpeech: return "可以先回聽原音，再用其他語言設定重新轉錄。"
        }
    }

    private func statusIcon(_ status: Recording.Status) -> String {
        switch status {
        case .recording: "record.circle"
        case .new: "waveform"
        case .inProgress: "waveform.badge.clock"
        case .interrupted: "pause.circle"
        case .complete: "checkmark.circle"
        case .noSpeech: "waveform.slash"
        }
    }

    private func reviewToggle(_ r: Recording) -> some View {
        let count = r.cues.reduce(0) { $0 + ($1.flagged ? 1 : 0) }
        return Button {
            reviewingOnly.toggle()
            currentReview = nil
        } label: {
            Label("待校對 \(count)", systemImage: reviewingOnly ? "flag.fill" : "flag")
                .font(.subheadline.weight(reviewingOnly ? .bold : .regular))
                .frame(minHeight: 44)
        }
        .buttonStyle(.borderless)
        .accessibilityLabel("待校對")
        .accessibilityValue(String(count))
        .accessibilityAddTraits(reviewingOnly ? .isSelected : [])
        .accessibilityIdentifier("review.filter")
    }

    private func nextFlag(in cues: [Cue], proxy: ScrollViewProxy) -> some View {
        let pending = cues.filter(\.flagged)
        return Button("下一個待校對", systemImage: "arrow.down") {
            let currentIndex = pending.firstIndex { $0.id == currentReview }
            guard let next = pending.isEmpty ? nil : pending[((currentIndex ?? -1) + 1) % pending.count] else { return }
            currentReview = next.id
            proxy.scrollTo(next.id, anchor: .center)
        }
        .font(.subheadline)
        .buttonStyle(.borderless)
        .disabled(pending.isEmpty)
        .frame(minHeight: 44)
        .accessibilityIdentifier("review.next")
    }

}

struct EditCue: View {
    @Environment(\.dismiss) private var dismiss
    @LocalState private var cue: Cue
    @LocalState private var applyAll=false
    @LocalState private var saveFailed=false
    /// The segment was waiting for review when the sheet opened.
    private let wasFlagged: Bool
    let recordingID:UUID
    let hasOriginalSpeaker: Bool
    let isPreviewPlaying: Bool
    let replay: () -> Void
    let save: (Cue,Bool,Bool) -> Bool

    init(cue: Cue, recordingID: UUID, hasOriginalSpeaker: Bool, isPreviewPlaying: Bool,
         replay: @escaping () -> Void, save: @escaping (Cue, Bool, Bool) -> Bool) {
        // Opening a flagged segment to correct it is the review: saving clears the flag unless the person keeps it.
        var reviewed = cue
        reviewed.flagged = false
        _cue = LocalState(initialValue: reviewed)
        wasFlagged = cue.flagged
        self.recordingID = recordingID
        self.hasOriginalSpeaker = hasOriginalSpeaker
        self.isPreviewPlaying = isPreviewPlaying
        self.replay = replay
        self.save = save
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("原音") {
                    // The range sits on the same row, so the section is one tap target instead of two rows.
                    Button(action:replay) {
                        HStack {
                            Label(isPreviewPlaying ? "停止這段" : "回聽這一段",
                                  systemImage:isPreviewPlaying ? "stop.circle" : "play.circle")
                            Spacer(minLength: 8)
                            Text(Clock.range(cue.start, cue.end))
                                .font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                        }
                    }
                    .accessibilityLabel(isPreviewPlaying ? "停止這段" : "回聽這一段")
                    .accessibilityValue("從 " + Clock.short(cue.start) + " 到 " + Clock.short(cue.end))
                    .accessibilityIdentifier("review.clip.play")
                }
                Section {
                    TextEditor(text:$cue.text).frame(minHeight:120).accessibilityLabel("逐字稿文字")
                    Toggle("標為待校對",isOn:$cue.flagged)
                        .accessibilityIdentifier("review.clip.flag")
                } header: { Text("這一段") } footer: {
                    if wasFlagged && !cue.flagged {
                        Text("儲存後，這段會標為已校對。若還要再確認，請打開「標為待校對」。")
                    }
                }
                #if canImport(MLX)
                BlackBearSegmentRetest(recordingID:recordingID,cue:cue) { candidate in cue.text=candidate }
                #endif
                Section("發言人") {
                    TextField("例如：受訪者",text:Binding(get:{cue.speaker ?? ""},set:{cue.speaker=$0.isEmpty ? nil : $0}))
                    if hasOriginalSpeaker { Toggle("同時改其他同名發言段落",isOn:$applyAll) }
                }
                Section {
                    Button("儲存並回聽",systemImage:"checkmark.circle") { finish(listen:true) }
                        .accessibilityIdentifier("review.clip.saveReplay")
                    if saveFailed {
                        Label("這次未能儲存，你的修改還在這裡。請再試一次。",systemImage:"exclamationmark.circle")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .navigationTitle("校對逐字稿").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement:.confirmationAction) { Button("儲存") { finish(listen:false) } }
            }
        }
    }
    private func finish(listen:Bool) {
        if save(cue,applyAll,listen) { dismiss() }
        else { saveFailed=true }
    }
}
struct PrivacyView: View {
    @Environment(\.dismiss) private var dismiss
    #if DEBUG && targetEnvironment(simulator)
    /// UI fixture (BLACKBEAR_UI_HOME_SHEET=policy): open the policy page directly, for review screenshots.
    @State private var showingPolicy = ProcessInfo.processInfo.environment["BLACKBEAR_UI_HOME_SHEET"] == "policy"
    #else
    @State private var showingPolicy = false
    #endif
    var body: some View {
        NavigationStack {
            List {
                Section("裝置端轉錄") {
                    Text("錄音、錄影、逐字稿與校對結果存在這台裝置。所有辨識都使用本機 BlackBear；沒有模型包時，不會改用其他語音引擎。")
                }
                #if canImport(MLX)
                BlackBearSettingsSection()
                #else
                Section("BlackBear-ASR") {
                    Text("這個組建未含原生 BlackBear，可匯入由另一台本機處理的結果。")
                    Text("BlackBear 臺語模式輸出華語字幕。模型描述情緒、環境和多人重疊等結果要回聽核對。")
                }
                #endif
                Section("資料控制") {
                    Text("分享是你主動操作的。此 App 不會把錄音或錄影放進雲端備份；請自行匯出重要原檔和逐字稿。")
                    NavigationLink("隱私權政策與資料管理") { BlackBearPrivacyPolicy() }
                }
            }
            .navigationTitle("引擎與隱私")
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("完成") { dismiss() } } }
            .navigationDestination(isPresented: $showingPolicy) { BlackBearPrivacyPolicy() }
        }
    }
}
struct BlackBearPrivacyPolicy: View {
    var body:some View {
        List {
            Section("裝置端處理") {
                Text("黑熊聽寫不要求建立帳號，也不含廣告或使用分析。錄音、錄影、匯入影音、逐字稿、詞表與標記由 BlackBear 在這台裝置上處理；App 不會自動傳給開發者或雲端辨識服務。")
            }
            Section("相機、麥克風與匯入") {
                Text("只有在你開始錄影時才會要求相機權限。開始錄音或錄影時會要求麥克風權限。拒絕權限後仍可匯入現有的音訊和影片。你主動分享或匯出時，檔案才會交給你指定的目的地。")
            }
            Section("Apple Watch") {
                Text("在手錶上開始聽寫時，才會要求手錶的麥克風權限。錄下的聽寫在錶上辨識，再透過 Apple 的手錶與 iPhone 連線傳到你配對的 iPhone；iPhone 確認存好後，錶上的這段錄音就會刪除。最近一次的逐字稿會留在錶上，可隨時清除。")
            }
            Section("保留與刪除") {
                Text("你可隨時匯出或刪除 App 內的錄音、錄影及逐字稿。已另外分享的副本須在該服務自行管理。刪除 App 前，請先匯出重要資料。")
            }
            Section("費用") {
                Text("黑熊聽寫免費提供，沒有 App 內購買、訂閱或廣告，也不會接觸任何付款資料。")
            }
        }
        .navigationTitle("隱私權政策")
    }
}
private extension TranscriptFormat {
    var exportTitle: String {
        switch self {
        case .txt: "純文字（TXT）"
        case .srt: "影片字幕（SRT）"
        case .vtt: "網頁字幕（VTT）"
        case .json: "結構化資料（JSON）"
        }
    }
}
struct ShareFile: Identifiable { var id: URL { url }; let url: URL }
struct ShareSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ c: UIActivityViewController, context: Context) {}
}
