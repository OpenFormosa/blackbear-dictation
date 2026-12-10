import SwiftUI
import AVFoundation

/// Presentation-only surfaces; recording, recognition, and storage remain in Workspace.
enum BearPalette {
    static let ink = Color(uiColor: .label)
    static let paper = Color(uiColor: .systemBackground)
    static let grouped = Color(uiColor: .systemGroupedBackground)
    static let accent = Color(red: 0.32, green: 0.91, blue: 0.74)
    static let hero = Color(red: 0.06, green: 0.15, blue: 0.17)
    static let action = Color(uiColor: UIColor { trait in
        trait.userInterfaceStyle == .dark
            ? UIColor(red: 0.34, green: 0.87, blue: 0.74, alpha: 1)
            : UIColor(red: 0.00, green: 0.39, blue: 0.40, alpha: 1)
    })
    /// Text on an `action` fill. White on dark mint is about 1.7:1; dark mode needs ink instead.
    static let onAction = Color(uiColor: UIColor { trait in
        trait.userInterfaceStyle == .dark ? UIColor(red: 0.06, green: 0.15, blue: 0.17, alpha: 1) : .white
    })
}

/// One wording for each state, on the library row and on the recording page alike.
extension Recording.Status {
    var displayLabel: String {
        switch self {
        case .recording: "錄音中"
        case .new: "尚未轉錄"
        case .inProgress: "轉錄中"
        case .interrupted: "已暫停，可繼續"
        case .complete: "逐字稿已完成"
        case .noSpeech: "沒有辨識到語音"
        }
    }
}

extension Recording {
    /// `.interrupted` also marks a recording the system ended early, before any transcription.
    /// 「已暫停，可繼續」 would then suggest the recording itself can be resumed.
    var captureCutShort: Bool { status == .interrupted && transcriptionRun == nil && progressSeconds == 0 }
    var statusLabel: String { captureCutShort ? "錄製中斷，尚未轉錄" : status.displayLabel }
}

/// Clock text without an hour field that is always zero, as the transcript rows show it.
enum Clock {
    static func short(_ seconds: TimeInterval) -> String {
        let full = String(TranscriptFormat.time(seconds).dropLast(4))
        return full.hasPrefix("00:") ? String(full.dropFirst(3)) : full
    }
    /// For a range inside one recording: hours only when the recording reaches an hour.
    static func range(_ start: TimeInterval, _ end: TimeInterval) -> String {
        let hours = end >= 3600
        let text = { (t: TimeInterval) in hours ? String(TranscriptFormat.time(t).dropLast(4)) : short(t) }
        return text(start) + "–" + text(end)
    }
}

struct ProductHomeSurface: View {
    @EnvironmentObject private var workspace: Workspace
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    let query: String
    let open: (UUID) -> Void
    let record: (Bool) -> Void
    let video: () -> Void
    let importMedia: () -> Void
    @LocalState private var unfinishedOnly = false

    /// The active model status is provided by the workspace.
    var captionEngineLabel: String = "BlackBear 裝置端"

    private var term: String { query.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var matches: [Recording] {
        workspace.recordings.filter { item in
            (!unfinishedOnly || (item.status != .complete && item.status != .noSpeech))
            && (term.isEmpty || item.title.localizedStandardContains(term)
                || item.searchableCues.contains { $0.display.localizedStandardContains(term) })
        }
    }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 20) {
                if term.isEmpty {
                    if workspace.activeCapture == nil { primaryActions }
                    else { activeCaptureHeader }
                    if let id = workspace.working, let item = workspace.get(id) { job(item) }
                }
                VStack(alignment: .leading, spacing: 8) {
                    if workspace.recordings.isEmpty {
                        libraryHeading.frame(minHeight: 44)
                    } else {
                        ViewThatFits(in: .horizontal) {
                            HStack { libraryHeading; Spacer(minLength: 12); libraryFilter }
                            VStack(alignment: .leading, spacing: 8) { libraryHeading; libraryFilter }
                        }
                    }
                    if matches.isEmpty {
                        ContentUnavailableView {
                            Label(emptyTitle, systemImage: term.isEmpty ? "waveform" : "magnifyingglass")
                        } description: {
                            Text(emptyDescription)
                        }
                        .frame(maxWidth: .infinity)
                        .background(BearPalette.paper, in: RoundedRectangle(cornerRadius: 18))
                    } else {
                        ForEach(matches) { item in
                            Button { open(item.id) } label: { recordingRow(item) }
                                .buttonStyle(.plain)
                                .accessibilityHint("打開錄音和逐字稿")
                        }
                    }
                }
            }
            .frame(maxWidth: 720)
            .padding(.horizontal, 18)
            .padding(.top, 10)
            .padding(.bottom, 28)
            .frame(maxWidth: .infinity)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if term.isEmpty { captureDock }
        }
        .background(BearPalette.grouped)
        .scrollDismissesKeyboard(.interactively)
    }

    private var primaryActions: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("開始聽寫")
                    .font(.headline)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: 8)
                Label("離線處理", systemImage: "lock.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(BearPalette.action)
                    .fixedSize(horizontal: true, vertical: false)
            }
            if workspace.working != nil {
                // The cards below are dimmed while BlackBear is busy; say why instead of leaving dead buttons.
                Label("BlackBear 正在處理一份錄音。完成或暫停後，才能開始新的錄音或匯入。", systemImage: "hourglass")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("home.busy")
            }
            captureActions
                .disabled(workspace.working != nil)
                .opacity(workspace.working == nil ? 1 : 0.55)
        }
    }

    private var captureActions: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button { record(true) } label: {
                HStack(spacing: 12) {
                    Image(systemName: "waveform")
                        .font(.title2.weight(.semibold))
                        .foregroundStyle(BearPalette.accent)
                        .frame(width: 44, height: 44)
                        .background(.white.opacity(0.1), in: RoundedRectangle(cornerRadius: 12))
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 4) {
                        Text("即時聽寫").font(.title2.bold())
                        Text(captionEngineLabel)
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.84))
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: "chevron.right")
                        .font(.caption.bold())
                        .foregroundStyle(BearPalette.accent)
                        .accessibilityHidden(true)
                }
                .foregroundStyle(.white)
                .padding(14)
                .background(BearPalette.hero, in: RoundedRectangle(cornerRadius: 18))
                .contentShape(RoundedRectangle(cornerRadius: 18))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("即時聽寫")
            .accessibilityHint("錄音時同步顯示字幕")
            .accessibilityIdentifier("captions.open")

            let layout = dynamicTypeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout(spacing: 8))
                : AnyLayout(HStackLayout(alignment: .top, spacing: 10))
            layout {
                quickAction("錄影＋字幕", icon: "video.fill", detail: "拍片時顯示台詞", action: video)
                    .accessibilityHint("開啟錄影設定")
                    .accessibilityIdentifier("video.open")
                quickAction("匯入檔案", icon: "square.and.arrow.down", detail: "音訊或影片轉文字", action: importMedia)
                    .accessibilityHint("選取音訊或影片")
                    .accessibilityIdentifier("media.import")
            }
            // Both cards as tall as the taller one.
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Where the capture screen is, while it records behind the library.
    private var returnLabel: String {
        workspace.capturingVideo ? "返回錄影" : (workspace.liveCaptureID != nil ? "返回即時台詞" : "返回錄音")
    }

    private var activeCaptureHeader: some View {
        Button {
            if let id = workspace.activeCapture { open(id) }
        } label: {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 6) {
                    Label(workspace.capturingVideo ? "正在錄影" : "正在錄音",
                          systemImage: workspace.capturingVideo ? "video.fill" : "record.circle")
                        .font(.title2.bold())
                    Text(Clock.short(workspace.timeline))
                        .font(.body.monospacedDigit())
                        .foregroundStyle(.white.opacity(0.85))
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                Image(systemName: "chevron.right")
                    .font(.caption.bold())
                    .foregroundStyle(BearPalette.accent)
                    .accessibilityHidden(true)
            }
            .foregroundStyle(.white)
            .padding(16)
            .background(BearPalette.hero, in: RoundedRectangle(cornerRadius: 18))
            .contentShape(RoundedRectangle(cornerRadius: 18))
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits([.isHeader, .updatesFrequently])
        .accessibilityHint(returnLabel)
    }

    private func quickAction(_ title: String, icon: String, detail: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 5) {
                // Symbols differ in height (video.fill is short and wide); a fixed box keeps the titles level.
                Image(systemName: icon)
                    .font(.headline)
                    .foregroundStyle(BearPalette.action)
                    .frame(height: 24, alignment: .leading)
                    .accessibilityHidden(true)
                Text(title).font(.headline).foregroundStyle(BearPalette.ink)
                Text(detail).font(.caption).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, minHeight: 65, maxHeight: .infinity, alignment: .topLeading)
            .multilineTextAlignment(.leading)
            .padding(12)
            .background(BearPalette.paper, in: RoundedRectangle(cornerRadius: 14))
            .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(Color.primary.opacity(0.08)) }
            .contentShape(RoundedRectangle(cornerRadius: 14))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
    }

    private var captureDock: some View {
        VStack(spacing: 0) {
            Divider()
            Button {
                if let id = workspace.activeCapture { open(id) } else { record(false) }
            } label: {
                Label(workspace.activeCapture == nil ? "開始錄音" : returnLabel,
                      systemImage: workspace.activeCapture == nil ? "mic.fill" : "record.circle")
                    .font(.headline)
                    .foregroundStyle(BearPalette.onAction)
                    .frame(maxWidth: .infinity, minHeight: 46)
            }
            .buttonStyle(.borderedProminent)
            .buttonBorderShape(.capsule)
            .disabled(workspace.working != nil && workspace.activeCapture == nil)
            .accessibilityIdentifier("capture.primary")
            .padding(.horizontal, 18)
            .padding(.vertical, 8)
            .frame(maxWidth: 720)
        }
        .frame(maxWidth: .infinity)
        .background(.regularMaterial)
    }

    private var libraryHeading: some View {
        Text(term.isEmpty ? "我的錄音" : "搜尋結果")
            .font(.title3.bold())
            .accessibilityAddTraits(.isHeader)
    }

    private var libraryFilter: some View {
        Menu {
            Button { unfinishedOnly = false } label: {
                if unfinishedOnly { Text("全部錄音") } else { Label("全部錄音", systemImage: "checkmark") }
            }
            Button { unfinishedOnly = true } label: {
                if unfinishedOnly { Label("尚未完成", systemImage: "checkmark") } else { Text("尚未完成") }
            }
        } label: {
            Label(unfinishedOnly ? "尚未完成" : "全部錄音", systemImage: "line.3.horizontal.decrease")
                .font(.subheadline.weight(.medium))
                .frame(minHeight: 44)
        }
        .accessibilityLabel("篩選錄音")
        .accessibilityValue(unfinishedOnly ? "尚未完成" : "全部錄音")
    }

    private var emptyTitle: String {
        if !term.isEmpty { return "找不到符合的錄音" }
        return unfinishedOnly ? "沒有未完成的錄音" : "還沒有錄音"
    }

    private var emptyDescription: String {
        if !term.isEmpty { return "試著換個關鍵字，或把篩選切回全部錄音。" }
        return unfinishedOnly ? "可切回全部錄音，查看之前的逐字稿。" : "錄一段聲音或匯入檔案，開始建立你的逐字稿。"
    }

    private func recordingRow(_ item: Recording) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: item.isVideo ? "video" : (item.watch != nil ? "applewatch" : statusIcon(item.status)))
                .font(.body.weight(.medium))
                .foregroundStyle(Color(uiColor: .label))
                .frame(width: 39, height: 39)
                .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 10))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                Text(item.title).font(.headline).lineLimit(2)
                Text(item.created.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption).foregroundStyle(.secondary)
                Text((item.isVideo ? "影片・" : item.watch != nil ? "Apple Watch・" : "") + item.statusLabel)
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                if !term.isEmpty, let cue = item.searchableCues.first(where: { $0.display.localizedStandardContains(term) }) {
                    Text(Clock.short(cue.start) + "  " + cue.display)
                        .font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
                }
            }
            Spacer(minLength: 0)
            Image(systemName: "chevron.right")
                .font(.caption.weight(.semibold)).foregroundStyle(.tertiary)
                .accessibilityHidden(true)
                .padding(.top, 10)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .foregroundStyle(BearPalette.ink)
        .background(BearPalette.paper, in: RoundedRectangle(cornerRadius: 14))
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }

    private func job(_ item: Recording) -> some View {
        Button { open(item.id) } label: {
            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    let analyzing = workspace.analysisID == item.id
                    Label(analyzing ? "分析原音中" : "轉錄中",
                          systemImage: analyzing ? "sparkle.magnifyingglass" : "waveform.badge.mic").font(.headline)
                    Spacer()
                    if !analyzing {
                        Text(workspace.progress, format: .percent.precision(.fractionLength(0)))
                            .font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
                Text(item.title).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
                if workspace.analysisID != item.id {
                    ProgressView(value: min(1, max(0, workspace.progress))).accessibilityHidden(true)
                }
            }.padding(14).frame(maxWidth: .infinity, alignment: .leading)
                .foregroundStyle(BearPalette.ink)
                .background(BearPalette.paper, in: RoundedRectangle(cornerRadius: 15))
        }
        .buttonStyle(.plain)
        .accessibilityElement(children: .combine)
        .accessibilityHint("查看處理進度")
    }

    private func statusIcon(_ status: Recording.Status) -> String {
        switch status {
        case .recording: "record.circle"
        case .complete: "text.alignleft"
        case .inProgress: "hourglass"
        case .interrupted: "pause.circle"
        case .noSpeech: "speaker.slash"
        case .new: "waveform"
        }
    }
}

struct ProductCueRow: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let cue: Cue
    let isPlaying: Bool
    let canEdit: Bool
    let play: () -> Void
    let edit: () -> Void
    var isReviewTarget = false

    private var timestamp: String {
        let time = TranscriptFormat.time(cue.start).dropLast(4)
        return String(time.hasPrefix("00:") ? time.dropFirst(3) : time)
    }

    var body: some View {
        Group {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 2) { timeButton; transcriptButton }
            } else {
                HStack(alignment: .top, spacing: 12) { timeButton; transcriptButton }
            }
        }
        .padding(.vertical, 4)
        .listRowBackground(isPlaying ? Color.teal.opacity(0.12) : (isReviewTarget ? Color.orange.opacity(0.12) : nil))
    }

    private var timeButton: some View {
        Button(action: play) {
            HStack(spacing: 5) {
                Image(systemName: isPlaying ? "waveform" : "play.fill")
                Text(timestamp).monospacedDigit()
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(BearPalette.action)
            .fixedSize()
            .padding(.horizontal, 8)
            .frame(minHeight: 44)
            .background(BearPalette.action.opacity(0.10), in: RoundedRectangle(cornerRadius: 9))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("從 \(timestamp) 播放原音")
        .accessibilityValue(isPlaying ? "正在播放這一段" : "")
    }

    private var transcriptButton: some View {
        Button(action: edit) {
            VStack(alignment: .leading, spacing: 4) {
                if let speaker = cue.speaker, !speaker.isEmpty {
                    Text(speaker).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
                Text(cue.text).foregroundStyle(BearPalette.ink).fixedSize(horizontal: false, vertical: true)
                if cue.flagged {
                    Label("待校對", systemImage: "flag.fill").font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!canEdit)
        .accessibilityHint(canEdit ? "編輯這一段逐字稿" : "")
    }
}

struct ProductCapturePanel: View {
    let elapsed: TimeInterval
    let stop: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label {
                Text("錄音中")
            } icon: {
                Image(systemName: "record.circle.fill").symbolEffect(.pulse, isActive: !reduceMotion)
            }
                .font(.headline)
                .foregroundStyle(Color(uiColor: .systemRed))
            Text(liveTranscriptTime(elapsed))
                .font(.largeTitle.monospacedDigit().weight(.semibold))
                .accessibilityLabel("錄音已進行 \(Int(max(0, elapsed))) 秒")
                .accessibilityAddTraits(.updatesFrequently)
            Text("鎖屏或切換 App 仍可錄音")
                .font(.caption).foregroundStyle(.secondary)
            Button(role: .destructive, action: stop) {
                Label("停止並儲存", systemImage: "stop.fill")
                    .font(.headline)
                    .frame(maxWidth: .infinity, minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(Color(uiColor: .systemRed))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.vertical, 8)
    }
}

private func liveTranscriptTime(_ seconds: TimeInterval) -> String {
    let full = String(TranscriptFormat.time(seconds).dropLast(4))
    return full.hasPrefix("00:") ? String(full.dropFirst(3)) : full
}

struct LiveTranscriptScreen: View {
    let elapsed: TimeInterval
    let mode: String
    let feed: LiveTranscriptFeed
    @Binding var largeText: Bool
    var camera: CameraMovieCapture? = nil
    var showsCamera = false
    var cameraAngle: CGFloat = 90
    var starting = false
    var finishing = false
    var backgroundGap = false
    let stop: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @LocalState private var showTranscript = false
    @LocalState private var following = true
    @LocalState private var gestureStart: CGFloat?
    @LocalState private var gestureInProgress = false

    @LocalState private var scrollPosition = ScrollPosition(edge: .bottom)
    private var transcriptFont: Font { largeText ? .title2 : .body }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if showsCamera && !showTranscript {
                Group {
                    if starting {
                        ZStack {
                            Color.black
                            ProgressView("相機準備中").foregroundStyle(.white).tint(.white)
                        }
                        .accessibilityIdentifier("live.camera.starting")
                    } else if let camera { CameraPreview(preview: camera.previewLayer, angle: cameraAngle) }
                    else { Color.black }
                }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(.black)
                    .clipped()
                    .overlay(alignment: .bottom) {
                        if let line = feed.cameraLine(at: elapsed) {
                            CinemaSubtitle(text: line, largeText: largeText)
                                .padding(.horizontal, 16).padding(.bottom, 18)
                        }
                    }
                    .accessibilityIdentifier("live.camera")
            } else {
                transcriptScroll
            }
            Divider()
            dock
        }
        .background(BearPalette.paper)
    }

    private var transcriptScroll: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                if feed.segments.isEmpty && feed.current == nil && feed.draft.isEmpty {
                    emptyState
                } else {
                    ForEach(feed.segments) { row($0) }
                    if let current = feed.current { row(current) }
                    if !feed.draft.isEmpty { draftRow }
                }
            }
            .frame(maxWidth: 660)
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity)
        }
        .accessibilityIdentifier("live.transcript")
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        .scrollPosition($scrollPosition)
        .defaultScrollAnchor(.top, for: .alignment)
        .onScrollPhaseChange { _, phase, context in
            if phase == .interacting, gestureStart == nil {
                gestureStart = context.geometry.contentOffset.y
                gestureInProgress = true
            } else if phase == .idle {
                if let start = gestureStart, context.geometry.contentOffset.y < start - 12 {
                    following = false
                }
                gestureStart = nil
                gestureInProgress = false
            }
        }
        .task {
            // The first lazy layout can finish after this sheet is visible.
            try? await Task.sleep(for: .milliseconds(180))
            if !Task.isCancelled, following && !gestureInProgress { scrollPosition.scrollTo(edge: .bottom) }
        }
        .onChange(of: feed) { _, _ in
            if following && !gestureInProgress { scrollPosition.scrollTo(edge: .bottom) }
        }
        .onChange(of: largeText) { _, _ in
            if following { scrollPosition.scrollTo(edge: .bottom) }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !following {
                Button {
                    following = true
                    if reduceMotion { scrollPosition.scrollTo(edge: .bottom) }
                    else { withAnimation(.easeOut(duration: 0.22)) { scrollPosition.scrollTo(edge: .bottom) } }
                } label: {
                    Label("回到最新", systemImage: "arrow.down")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(BearPalette.onAction)
                        .padding(.horizontal, 6).frame(minHeight: 44)
                }
                .buttonStyle(.borderedProminent)
                .tint(BearPalette.action)
                .accessibilityIdentifier("live.jump")
                .frame(maxWidth: .infinity)
                .padding(.vertical, 5)
                .background(.regularMaterial)
            }
        }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(showsCamera && !showTranscript ? "即時字幕" : "即時台詞")
                    .font(.headline).accessibilityAddTraits(.isHeader)
                Text(mode).font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 4)
            if showsCamera {
                Button {
                    showTranscript.toggle()
                } label: {
                    Image(systemName: showTranscript ? "video" : "text.alignleft")
                        .frame(width: 44, height: 44)
                }
                .buttonStyle(.bordered)
                .tint(BearPalette.action)
                .accessibilityLabel(showTranscript ? "顯示鏡頭" : "顯示逐字稿")
                .accessibilityIdentifier("live.toggleView")
            }
            Button {
                largeText.toggle()
            } label: {
                Image(systemName: "textformat.size")
                    .font(.body.weight(.semibold))
                    .frame(width: 44, height: 44)
                    .background(largeText ? BearPalette.action.opacity(0.13) : Color.clear, in: RoundedRectangle(cornerRadius: 12))
            }
            .buttonStyle(.plain)
            .foregroundStyle(BearPalette.action)
            .accessibilityLabel("放大字幕")
            .accessibilityValue(largeText ? "已開啟" : "已關閉")
            .accessibilityIdentifier("taiwan.caption.large")
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 10)
    }

    private func row(_ segment: LiveTranscriptFeed.Segment) -> some View {
        ScriptCueBlock(text: segment.text, start: segment.start, font: transcriptFont,
                       identifier: "live.segment.\(Int(segment.start * 100))")
    }

    private var draftRow: some View {
        ScriptCueBlock(text: feed.draft, start: nil, font: transcriptFont, draft: true, identifier: "live.draft")
    }

    private var emptyState: some View {
        ContentUnavailableView {
            Label(feed.notice == .stopped ? "字幕預覽已停止" : "等待語音", systemImage: "waveform")
        } description: {
            Text(feed.notice == .stopped ? (showsCamera ? "你仍可繼續錄影，儲存後再轉錄影片聲音。" : "你仍可繼續錄音，儲存後再轉錄。") : "聽到語音後，逐字稿會依時間分段顯示。")
        }
        .padding(.vertical, 20)
    }

    private var dock: some View {
        VStack(alignment: .leading, spacing: 8) {
            if backgroundGap && !showsCamera {
                Label("背景時段保留原音，儲存後可轉錄完整錄音。", systemImage: "clock.arrow.circlepath")
                    .font(.footnote).foregroundStyle(.secondary)
                    .accessibilityIdentifier("live.backgroundGap")
            }
            if let notice = feed.notice {
                Label(notice == .lagging ? "字幕暫時跟不上，錄製仍在繼續。" : (showsCamera ? "字幕預覽已停止，影片會繼續錄製，儲存後可轉錄。" : "字幕預覽已停止，錄音仍在繼續。"),
                      systemImage: "info.circle")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if !showsCamera && !backgroundGap {
                Label("鎖屏或切換 App 仍可錄音", systemImage: "mic.badge.plus")
                    .font(.caption).foregroundStyle(.secondary)
                    .accessibilityIdentifier("live.backgroundHint")
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { recordingStatus; Spacer(minLength: 0); stopButton }
                VStack(alignment: .leading, spacing: 7) { recordingStatus; stopButton }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 9)
        .frame(maxWidth: 660)
        .frame(maxWidth: .infinity)
        .background(BearPalette.paper)
    }

    private var recordingStatus: some View {
        Label {
            Text(starting ? "相機準備中" : finishing ? "儲存影片中" : (showsCamera ? "錄影中  " : "錄音中  ") + liveTranscriptTime(elapsed))
                .monospacedDigit()
        } icon: {
            // A red dot only while something is really being recorded; it pulses so a glance confirms it.
            if starting || finishing {
                ProgressView().controlSize(.small)
            } else {
                Image(systemName: "record.circle.fill")
                    .foregroundStyle(Color(uiColor: .systemRed))
                    .symbolEffect(.pulse, isActive: !reduceMotion)
            }
        }
        .font(.subheadline.weight(.semibold))
        .fixedSize(horizontal: true, vertical: false)
        .accessibilityLabel(starting ? "相機準備中" : finishing ? "儲存影片中" : (showsCamera ? "錄影" : "錄音") + "已進行 \(Int(max(0, elapsed))) 秒")
        .accessibilityAddTraits(.updatesFrequently)
    }

    private var stopButton: some View {
        Button(role: .destructive, action: stop) {
            Label(finishing ? "儲存中" : "停止並儲存", systemImage: "stop.fill")
                .font(.subheadline.weight(.semibold))
                .fixedSize(horizontal: true, vertical: false)
                .frame(minHeight: 44)
        }
        .buttonStyle(.bordered)
        // The app tint is teal; recording controls read as red everywhere else on iOS.
        .tint(Color(uiColor: .systemRed))
        .disabled(starting || finishing)
        .accessibilityIdentifier("live.stop")
    }
}

/// Stage-script styling shared by live and recorded caption previews.
struct ScriptCueBlock: View {
    let text: String
    let start: TimeInterval?
    var font: Font = .body
    var speaker: String? = nil
    var draft = false
    var identifier: String? = nil
    var body: some View {
        let lines = SubtitleDialogue.lines(text)
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                if let start {
                    Text(liveTranscriptTime(start))
                        .monospacedDigit()
                        .accessibilityLabel("錄音第 \(Int(max(0, start))) 秒")
                }
                if let speaker, !speaker.isEmpty { Text(speaker) }
                else if draft { Label("暫定台詞", systemImage: "waveform") }
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(draft ? Color.secondary : BearPalette.action)
            if lines.count <= 1 {
                Text(lines.first ?? text)
                    .font(font)
                    .foregroundStyle(draft ? Color.secondary : Color.primary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier(identifier ?? "script.line")
            } else {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { _, line in
                        Text(line)
                            .font(font)
                            .foregroundStyle(draft ? Color.secondary : Color.primary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(text)
                .accessibilityIdentifier(identifier ?? "script.line")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .background(draft ? BearPalette.action.opacity(0.06) : BearPalette.grouped,
                    in: RoundedRectangle(cornerRadius: 11))
        .overlay(alignment: .leading) {
            Capsule().fill(draft ? Color.secondary.opacity(0.28) : BearPalette.action.opacity(0.70))
                .frame(width: 3).padding(.vertical, 10).accessibilityHidden(true)
        }
        .padding(.vertical, 4)
    }
}

/// Isolate four-Hz player ticks from the virtualized transcript list.
struct ProductPlaybackDock: View {
    @ObservedObject var clock: PlaybackPulse
    let isPlaying: Bool
    let duration: TimeInterval
    let play: (TimeInterval,Float) -> Void
    let pause: () -> Void
    let setRate: (Float) -> Void
    var seekWhilePaused: ((TimeInterval) -> Void)? = nil
    var body: some View {
        ProductPlaybackPanel(isPlaying:isPlaying,position:clock.position,duration:duration,
                             play:play,pause:pause,setRate:setRate,seekWhilePaused:seekWhilePaused)
    }
}

struct ProductPlaybackPanel: View {
    let isPlaying: Bool
    let position: TimeInterval
    let duration: TimeInterval
    let play: (TimeInterval, Float) -> Void
    let pause: () -> Void
    let setRate: (Float) -> Void
    /// Called for a seek while not playing (a video then shows that frame and its subtitle).
    var seekWhilePaused: ((TimeInterval) -> Void)? = nil
    @LocalState private var bookmark: TimeInterval = 0
    @LocalState private var scrub: TimeInterval? = nil
    @AppStorage("playback.rate") private var rate = 1.0

    private var elapsed: TimeInterval { PlaybackTime.clamped(scrub ?? (isPlaying ? position : bookmark), duration: duration) }
    private var speedLabel: String { rate.formatted(.number.precision(.fractionLength(0...2))) + "×" }

    var body: some View {
        VStack(spacing: 2) {
            if duration > 0 {
                Slider(value: Binding(get: { elapsed }, set: { scrub = $0 }), in: 0...duration) { editing in
                    if !editing, let target = scrub { seek(target); scrub = nil }
                }
                .accessibilityAdjustableAction { direction in
                    switch direction {
                    case .increment: seek(elapsed + 5)
                    case .decrement: seek(elapsed - 5)
                    @unknown default: break
                    }
                }
                .accessibilityLabel("原音播放進度")
                .accessibilityValue("\(time(elapsed)) ／ \(time(duration))")
                .accessibilityIdentifier("playback.seek")
                HStack {
                    Text(time(elapsed))
                    Spacer()
                    Text(time(duration))
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            }
            HStack(spacing: 16) {
                Button { seek(elapsed - 10) } label: {
                    Image(systemName: "gobackward.10").frame(minWidth: 44, minHeight: 44)
                }
                .accessibilityLabel("倒回 10 秒").disabled(elapsed <= 0)
                Button {
                    if isPlaying { bookmark = elapsed; pause() }
                    else { play(duration > 0 && bookmark >= duration - 0.05 ? 0 : bookmark, Float(rate)) }
                } label: {
                    Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                        .font(.title3.weight(.semibold))
                        .frame(minWidth: 44, minHeight: 44)
                        .background(Color.teal.opacity(0.14), in: Circle())
                }
                .accessibilityLabel(isPlaying ? "暫停原音" : "播放原音")
                .accessibilityIdentifier("playback.toggle")
                Button { seek(elapsed + 10) } label: {
                    Image(systemName: "goforward.10").frame(minWidth: 44, minHeight: 44)
                }
                .accessibilityLabel("快轉 10 秒").disabled(duration <= 0 || elapsed >= duration)
                Menu {
                    ForEach([0.75, 1.0, 1.25, 1.5, 2.0], id: \.self) { choice in
                        Button {
                            rate = choice
                            setRate(Float(choice))
                        } label: {
                            let name = choice.formatted(.number.precision(.fractionLength(0...2))) + "×"
                            if choice == rate { Label(name, systemImage: "checkmark") } else { Text(name) }
                        }
                    }
                } label: {
                    Text(speedLabel).font(.subheadline.weight(.semibold)).frame(minWidth: 44, minHeight: 44)
                }
                .accessibilityLabel("播放速度")
                .accessibilityValue(speedLabel)
                .accessibilityIdentifier("playback.rate")
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 6)
        .frame(maxWidth: 620)
        .frame(maxWidth: .infinity)
        .background(alignment: .top) { Divider() }
        .background(.regularMaterial)
        // The transcript above is what grows with larger text; the controls stay usable at accessibility1.
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .onChange(of: isPlaying) { _, playing in
            if !playing { bookmark = PlaybackTime.clamped(position, duration: duration) }
        }
    }

    private func seek(_ target: TimeInterval) {
        bookmark = PlaybackTime.clamped(target, duration: duration)
        if isPlaying { play(bookmark, Float(rate)) } else { seekWhilePaused?(bookmark) }
    }

    private func time(_ seconds: TimeInterval) -> String {
        duration >= 3600 ? String(TranscriptFormat.time(seconds).dropLast(4)) : Clock.short(seconds)
    }
}

private struct CinemaSubtitle: View {
    let text: String
    var largeText = false
    /// Live captions keep the newest words (cut at the head); a recorded page is already sized to fit.
    var live = true
    var body: some View {
        ViewThatFits(in: .vertical) {
            style(largeText ? .title2 : .headline)
            style(.subheadline)
        }
        .accessibilityIdentifier("cinema.subtitle")
        .allowsHitTesting(false)
    }
    private func style(_ font: Font) -> some View {
        Text(text)
            .font(font.weight(.semibold))
            .foregroundStyle(.white)
            .lineLimit(live ? 2 : 3)
            .truncationMode(live ? .head : .tail)
            .minimumScaleFactor(live ? 1 : 0.75)
            .multilineTextAlignment(.center)
            .lineSpacing(3)
            .padding(.horizontal, 13)
            .padding(.vertical, 8)
            .background(.black.opacity(0.76), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// Shows the capture's own preview layer. It must never set a session here: connecting a preview
/// to the running session reconfigures it and ends the movie being recorded.
private struct CameraPreview: UIViewRepresentable {
    let preview: AVCaptureVideoPreviewLayer
    let angle: CGFloat

    final class Surface: UIView {
        var preview: AVCaptureVideoPreviewLayer? {
            didSet {
                guard oldValue !== preview else { return }
                oldValue?.removeFromSuperlayer()
                if let preview { layer.addSublayer(preview) }
                setNeedsLayout()
            }
        }
        override func layoutSubviews() {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            preview?.frame = bounds
            CATransaction.commit()
        }
    }

    func makeUIView(context: Context) -> Surface {
        let view = Surface()
        view.backgroundColor = .black
        view.preview = preview
        return view
    }

    func updateUIView(_ view: Surface, context: Context) {
        view.preview = preview
        if let connection = preview.connection, connection.isVideoRotationAngleSupported(angle),
           connection.videoRotationAngle != angle {
            connection.videoRotationAngle = angle
        }
    }

    static func dismantleUIView(_ view: Surface, coordinator: ()) {
        view.preview = nil
    }
}

struct RecordedVideoPanel: View {
    let url: URL
    let player: AVPlayer?
    @ObservedObject var clock: PlaybackPulse
    let cues: [Cue]
    let play: () -> Void
    @LocalState private var poster: UIImage?
    @LocalState private var index = PlaybackCueIndex([])
    @LocalState private var cueText: [UUID: (start: TimeInterval, end: TimeInterval, text: String)] = [:]
    /// Width over height as the video is shown. Phone videos are usually portrait.
    @LocalState private var aspect: CGFloat = 16.0 / 10.0

    var body: some View {
        if aspect >= 1 {
            panel.frame(maxWidth: .infinity).aspectRatio(aspect, contentMode: .fit).clipped()
        } else {
            // Full width would make a portrait video taller than the screen and hide the transcript;
            // cap its height and let black bars fill the sides.
            panel.frame(maxWidth: .infinity)
                .containerRelativeFrame(.vertical) { length, _ in min(length * 0.5, 460) }
                .clipped()
        }
    }

    private var panel: some View {
        ZStack {
            Color.black
            if let player {
                VideoPlayerSurface(player: player)
            } else {
                if let poster {
                    Image(uiImage: poster).resizable().scaledToFit()
                }
                Button(action: play) {
                    Image(systemName: "play.fill")
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(width: 52, height: 52)
                        .background(.black.opacity(0.6), in: Circle())
                }
                .accessibilityLabel("播放影片")
                .accessibilityIdentifier("video.play")
            }
        }
        .overlay(alignment: .bottom) {
            // The whole cue, a page at a time, never only its last words.
            if player != nil, let id = index.cue(at: clock.position), let cue = cueText[id],
               let page = SubtitlePages.page(cue.text, start: cue.start, end: cue.end, at: clock.position) {
                CinemaSubtitle(text: page, live: false)
                    .padding(.horizontal, 12).padding(.bottom, 10)
            }
        }
        .onChange(of: cues, initial: true) { _, value in
            index = PlaybackCueIndex(value)
            cueText = value.reduce(into: [:]) { $0[$1.id] = ($1.start, $1.end, $1.display) }
        }
        .task(id: url) {
            if let track = try? await AVURLAsset(url: url).loadTracks(withMediaType: .video).first,
               let (size, transform) = try? await track.load(.naturalSize, .preferredTransform) {
                let shown = size.applying(transform)
                if abs(shown.width) > 0, abs(shown.height) > 0, !Task.isCancelled {
                    aspect = abs(shown.width) / abs(shown.height)
                }
            }
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: 720, height: 720)
            if let frame = try? await generator.image(at: .zero), !Task.isCancelled {
                poster = UIImage(cgImage: frame.image)
            }
        }
    }
}

private struct VideoPlayerSurface: UIViewRepresentable {
    let player: AVPlayer

    final class Surface: UIView {
        override static var layerClass: AnyClass { AVPlayerLayer.self }
        var video: AVPlayerLayer { layer as! AVPlayerLayer }
    }

    func makeUIView(context: Context) -> Surface {
        let v = Surface()
        v.video.videoGravity = .resizeAspect
        v.video.player = player
        return v
    }

    func updateUIView(_ view: Surface, context: Context) {
        if view.video.player !== player { view.video.player = player }
    }
}
