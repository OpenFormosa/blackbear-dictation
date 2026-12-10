#if canImport(MLX)
import SwiftUI
import AVFoundation
import UniformTypeIdentifiers

struct BlackBearSettingsSection: View {
    @EnvironmentObject private var w: Workspace
    @StateObject private var state = InstallPresentation()
    final class InstallPresentation: ObservableObject {
        @Published var showing=false
        @Published var removing=false
    }
    var body: some View {
        Section("BlackBear 本機模型") {
            if let builtIn=w.bundledModel {
                Label { Text("BlackBear 已內建") } icon: {
                    Image(systemName:"checkmark.shield.fill").foregroundStyle(BearPalette.action)
                }
                Text("安裝後就能離線辨識，無須另外下載模型。")
                    .font(.caption).foregroundStyle(.secondary)
                Text("內建模型大小：約 " + ByteCountFormatter.string(fromByteCount:builtIn.model_bytes,countStyle:.file))
                    .font(.caption).foregroundStyle(.secondary)
                if w.legacyPackPresent {
                    Button("清除舊版模型副本",systemImage:"internaldrive",role:.destructive) { state.removing=true }
                        .disabled(w.nativeInstalling || w.working != nil || w.activeCapture != nil)
                }
            } else {
                Label { Text(w.nativePackReady ? "模型包已安裝" : "尚未匯入模型包") } icon: {
                    Image(systemName:w.nativePackReady ? "checkmark.shield.fill" : "square.and.arrow.down")
                        .foregroundStyle(w.nativePackReady ? BearPalette.action : Color.secondary)
                }
            }
            if let release = w.downloadRelease {
                if w.nativeDownloading {
                    ProgressView(value:Double(w.nativeDownloadBytes),total:Double(release.totalBytes)) {
                        Text("正在下載模型")
                    } currentValueLabel: {
                        Text(ByteCountFormatter.string(fromByteCount:w.nativeDownloadBytes,countStyle:.file)
                             + " ／ " + ByteCountFormatter.string(fromByteCount:release.totalBytes,countStyle:.file))
                    }
                    Button("暫停下載",systemImage:"pause.circle") { w.pauseModelDownload() }
                } else if !w.nativeInstalling {
                    Button(w.nativeDownloadBytes>0 ? "繼續下載模型" : (w.nativePackReady ? "下載並更換模型" : "下載 BlackBear 模型"),
                           systemImage:"arrow.down.circle") { w.downloadNativePack() }
                        .disabled(w.working != nil || w.activeCapture != nil)
                    Text("下載約 " + ByteCountFormatter.string(fromByteCount:release.totalBytes,countStyle:.file)
                         + "。中斷後可從上個完成的分段繼續。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            if w.nativeInstalling && !w.nativeDownloading { ProgressView("正在驗證與準備模型…") }
            if w.bundledModel == nil {
                Button(w.nativePackReady ? "更換本機模型包" : "匯入本機模型包") { state.showing=true }
                    .disabled(w.nativeInstalling || w.working != nil || w.activeCapture != nil)
                Text("開發版本可從「檔案」匯入獨立模型包。辨識不會退回雲端。")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .confirmationDialog("清除舊版模型副本？",isPresented:$state.removing,titleVisibility:.visible) {
            Button("只清除舊模型",role:.destructive) { w.removeOldModelCopy() }
        } message: {
            Text(w.pendingLegacyCount==0 ? "不會移除你的原音或逐字稿，也不會影響內建模型。"
                 : "有 \(w.pendingLegacyCount) 份舊稿可能無法沿用原設定續轉。你的原音和逐字稿仍會保留。")
        }
        .fileImporter(isPresented:$state.showing,allowedContentTypes:[.folder]) { result in
            switch result {
            case .success(let folder): w.installNativePack(folder)
            case .failure(let error): w.error = error.localizedDescription
            }
        }
    }
}

struct BlackBearOptions: View {
    let id: UUID
    @EnvironmentObject private var w: Workspace
    @Environment(\.dismiss) private var dismiss
    @StateObject private var input = OptionsState()
    final class OptionsState: ObservableObject {
        @Published var model = NativeOptions()
        @Published var restart = false
        @Published var experimental = false
    }
    /// Choosing a scene sets its language; picking another language by hand leaves the scene unset ("自訂").
    private var scene: Binding<TaiwanSpeechMode?> {
        Binding(get: { input.model.taiwanMode }, set: { if let mode = $0 { input.model.apply(mode) } })
    }
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker(selection:scene) {
                        ForEach(TaiwanSpeechMode.allCases) { mode in Text(mode.title).tag(Optional(mode)) }
                        if input.model.taiwanMode == nil { Text("自訂").tag(TaiwanSpeechMode?.none) }
                    } label: {
                        Label("語音場景",systemImage:"waveform.bubble")
                    }
                    .accessibilityIdentifier("taiwan.transcribe.mode")
                    if let mode=input.model.taiwanMode {
                        Text(mode.note).font(.caption).foregroundStyle(.secondary)
                    }
                    Picker("辨識語言（進階）",selection:$input.model.language) {
                        ForEach(NativeOptions.languages,id:\.0) { Text($0.1).tag($0.0) }
                    }.onChange(of:input.model.language) { _, value in
                        if input.model.taiwanMode?.language != value { input.model.taiwanMode=nil }
                    }
                } footer: {
                    Label("全部在這台裝置上處理，不會上傳。",systemImage:"lock.shield")
                }
                Section {
                    TextField("例如：臺北車站、OpenFormosa",text:$input.model.hotwords,axis:.vertical)
                        .lineLimit(2...4)
                    BlackBearTermPresets(words:$input.model.hotwords)
                } header: { Text("專名與術語") } footer: { Text("詞表只供校稿，不會套用到整份逐字稿。可在單段校對時挑選要試用的詞。") }
                Section("進階") {
                    Toggle("自動加標點",isOn:$input.model.punctuation)
                    DisclosureGroup("實驗選項",isExpanded:$input.experimental) {
                        Toggle("要求模型輸出 JSON",isOn:$input.model.outputJSON)
                        TextField("自訂提示詞（可留白）",text:$input.model.customInstruction,axis:.vertical)
                            .lineLimit(2...4)
                        Text("供測試模型行為，一般使用不需要調整。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let r=w.get(id), r.progressSeconds>0 || !r.cues.isEmpty {
                        Toggle("重轉，保留上一版供還原",isOn:$input.restart)
                        if !input.restart, r.transcriptionSettings?.usesLegacySessionHotwords == true {
                            Text("這份舊進度會保留原有的提示詞。要改用不套用整場詞表的新流程，請選擇重轉並保留上一版。")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if !input.restart, r.transcriptionSettings == nil {
                            Text("這是舊版建立的進度，未保存當時所有提示詞選項。續轉前請核對設定。")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .onAppear {
                if let r=w.get(id) {
                    if let saved=r.transcriptionSettings { input.model=NativeOptions(saved) }
                    else if let profile=r.captureProfile { input.model=NativeOptions(profile) }
                    else {
                        if r.language == nil { input.model.apply(.mandarinMixed) }
                        input.model.hotwords = r.glossary
                        if let lang=r.language,NativeOptions.languages.contains(where:{$0.0==lang}) { input.model.language=lang }
                    }
                    input.restart = r.engine != "BlackBear 裝置端" || r.status == .complete || r.status == .noSpeech
                        || (r.transcriptionSettings != nil && r.progressSeconds>0 && !w.canResumeDirectly(r))
                    input.experimental = input.model.outputJSON || !input.model.customInstruction.isEmpty
                }
            }
            .navigationTitle("BlackBear 轉錄").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement:.confirmationAction) {
                    Button(input.restart && (w.get(id)?.progressSeconds ?? 0)>0 ? "重新轉錄" : "開始") {
                        w.nativeTranscribe(id,options:input.model,restart:input.restart)
                        dismiss()
                    }
                        .disabled(!w.nativePackReady || w.working != nil || w.nativeInstalling)
                }
            }
        }
    }
}

/// UserDefaults is local to the app. No network or billing dependency.
struct BlackBearTermPresets: View {
    @Binding var words:String
    @AppStorage("blackbear.term-presets.v1") private var encoded=Data()
    @State private var showingName=false
    @State private var name=""
    private var presets:[TermPreset] { (try? JSONDecoder().decode([TermPreset].self,from:encoded)) ?? [] }
    var body: some View {
        Menu {
            if !presets.isEmpty {
                ForEach(presets) { preset in
                    Button(preset.name) { words=TermPreset.merge(preset.words,words) }
                }
                Menu("移除已存詞表") {
                    ForEach(presets) { preset in
                        Button(preset.name,role:.destructive) { persist(presets.filter { $0.id != preset.id }) }
                    }
                }
            }
            Button("把目前專名另存詞表",systemImage:"plus") { name=""; showingName=true }
                .disabled(TermPreset.list(words).isEmpty)
        } label: {
            Label("常用詞表",systemImage:"text.book.closed")
        }
        .alert("儲存常用詞表",isPresented:$showingName) {
            TextField("例如：受訪者名單",text:$name)
            Button("取消",role:.cancel) {}
            Button("儲存") {
                let label=String(name.trimmingCharacters(in:.whitespacesAndNewlines).prefix(36))
                let terms=TermPreset.list(words).joined(separator:"、")
                guard !label.isEmpty,!terms.isEmpty else { return }
                let rest=presets.filter { $0.name.compare(label,options:.caseInsensitive) != .orderedSame }
                persist([TermPreset(name:label,words:terms)] + Array(rest.prefix(15)))
            }
        } message: { Text("同名詞表會更新，錄音裡的既有逐字稿不變。") }
    }
    private func persist(_ list:[TermPreset]) {
        if let data=try? JSONEncoder().encode(list) { encoded=data }
    }
}

struct BlackBearSegmentRetest: View {
    let recordingID:UUID
    let cue:Cue
    let accept:(String)->Void
    @EnvironmentObject private var workspace:Workspace
    @Environment(\.scenePhase) private var phase
    @State private var expanded=false
    @State private var words=""
    @State private var candidate:String?
    @State private var failure:String?
    @State private var pending:Task<Void,Never>?
    private var fits:Bool { cue.end>cue.start && cue.end-cue.start<=6.4001 }
    var body:some View {
        Section {
            DisclosureGroup("用指定詞重聽這段",isExpanded:$expanded) {
                if !fits {
                    Text("這段超過 6.4 秒。只能重聽 6.4 秒以內的段落。").foregroundStyle(.secondary)
                } else {
                    Group {
                        TextField("這段可能說到的人名、地名或術語",text:$words,axis:.vertical)
                            .lineLimit(1...3)
                            .accessibilityIdentifier("review.hotwords.words")
                        let glossary=TermPreset.list(workspace.get(recordingID)?.glossary ?? "")
                        if !glossary.isEmpty {
                            Menu("從這份錄音的詞表選詞") {
                                ForEach(glossary,id:\.self) { term in
                                    Button(term) { words=TermPreset.list(words+"、"+term).joined(separator:"、") }
                                }
                            }
                            .accessibilityIdentifier("review.hotwords.glossary")
                        }
                    }
                    .disabled(pending != nil)
                    .onChange(of:words) { _, _ in candidate=nil; failure=nil }
                    if pending != nil {
                        ProgressView("BlackBear 正在重聽這段")
                        Button("停止") { pending?.cancel() }
                    } else {
                        Button("用這些詞重聽",systemImage:"waveform") { run() }
                            .disabled(!workspace.nativePackReady || workspace.working != nil || TermPreset.list(words).isEmpty)
                            .accessibilityIdentifier("review.hotwords.preview")
                    }
                    if let candidate {
                        VStack(alignment:.leading,spacing:10) {
                            Text("目前逐字稿").font(.caption).foregroundStyle(.secondary)
                            Text(cue.text).textSelection(.enabled)
                            Text("用指定詞重聽的結果").font(.caption).foregroundStyle(.secondary)
                            Text(candidate).textSelection(.enabled)
                        }
                        Button("採用到編輯框") { accept(candidate); self.candidate=nil; expanded=false }
                    }
                    if let failure { Text(failure).font(.caption).foregroundStyle(.secondary) }
                    Text("指定詞可能讓結果偏向那些詞，與原音不符。請先回聽；「採用」只會填入編輯框，按儲存才會更新。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .onDisappear { pending?.cancel() }
        .onChange(of:phase) { _, value in if value == .background { pending?.cancel() } }
    }
    private func run() {
        candidate=nil; failure=nil
        let requested = words
        pending=Task { @MainActor in
            defer { pending=nil }
            do { candidate=try await workspace.previewSegment(recordingID,cue:cue,words:requested) }
            catch { if !Task.isCancelled { failure=error.localizedDescription } }
        }
    }
}

struct BlackBearAnalysisOptions: View {
    let id: UUID
    let initialTime: Double
    let initialDraft: String
    @EnvironmentObject private var w: Workspace
    @Environment(\.dismiss) private var dismiss
    @StateObject private var input = AnalysisState()
    enum Mode: String, CaseIterable {
        case keyword="這段有沒有提到？", correct="用原音校對草稿", language="辨識語言",
             pitch="估計音高", speakers="判斷重疊人聲", overlap="嘗試分開轉寫",
             emotion="描述情緒（實驗）", environment="描述背景（實驗）", question="自訂音訊問題"
        var needsText: Bool { self == .keyword || self == .correct || self == .question }
        var detail: String {
            switch self {
            case .keyword: return "問這段聲音有沒有提到特定詞，與搜尋逐字稿是兩種不同操作。"
            case .correct: return "比對原音產生一份校對建議，正稿不會被自動覆蓋。"
            case .language: return "讓 BlackBear 描述聽到的語言；短片段及混講要回聽確認。"
            case .pitch: return "輸出是模型對基頻的估計，不是直接量測儀器。"
            case .speakers: return "回報可能的說話者數量與重疊，不會自動替人物命名。"
            case .overlap: return "嘗試把同時說話的人分開寫。可能漏句或多生發言人，務必人工核對。"
            case .emotion, .environment: return "發表文沒有提供這項能力的量化驗證。只供參考，不用來判斷人的狀態。"
            case .question: return "自由問題不一定可靠。答案保留原音入口。"
            }
        }
    }
    final class AnalysisState: ObservableObject {
        @Published var mode = Mode.keyword
        @Published var text = ""
        @Published var start = ""
    }
    /// The field shows whole seconds; untouched, it still means the exact segment start.
    private var startSeconds: Double? {
        input.start == Clock.short(initialTime) ? initialTime : AudioSearchWindow.seconds(from: input.start)
    }
    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("分析",selection:$input.mode) { ForEach(Mode.allCases,id:\.self) { Text($0.rawValue) } }
                    LabeledContent("開始時間") {
                        TextField("分:秒",text:$input.start)
                            .keyboardType(.numbersAndPunctuation)
                            .multilineTextAlignment(.trailing)
                            .accessibilityIdentifier("analysis.start")
                    }
                    if input.mode.needsText {
                        TextField(input.mode == .keyword ? "輸入要找的詞" : input.mode == .correct ? "貼上同一段的文字稿" : "例如：這段音訊是什麼語言？",
                                  text:$input.text,axis:.vertical).lineLimit(2...6)
                    }
                } footer: {
                    Text(input.mode.detail + "從開始時間起，最多分析 6.4 秒。")
                }
            }
            .onAppear { input.start = Clock.short(initialTime) }
            .onChange(of:input.mode) { _, m in input.text=m == .correct ? initialDraft : "" }
            .navigationTitle("分析一段錄音").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() } }
                ToolbarItem(placement:.confirmationAction) {
                    Button("分析") { run() }.disabled(!w.nativePackReady || startSeconds==nil ||
                        (input.mode.needsText && NativeOptions.clean(input.text).trimmingCharacters(in:.whitespacesAndNewlines).isEmpty))
                }
            }
        }
    }
    private func run() {
        guard let start=startSeconds else { return }
        let text=NativeOptions.clean(input.text)
        let task, prompt: String
        switch input.mode {
        case .keyword: task="qa_speech"; prompt="這段音訊有沒有提到「"+text+"」？"
        case .correct: task="correct"; prompt="請依據音訊校正這份草稿："+text
        case .question: task="describe"; prompt=text
        case .language: task="describe"; prompt="這段音訊是什麼語言？"
        case .pitch: task="describe"; prompt="說話者的音高大約多少？"
        case .speakers: task="describe"; prompt="這段音訊有幾位說話者？有沒有人同時說話？"
        case .emotion: task="describe"; prompt="說話者的情緒是什麼？"
        case .environment: task="describe"; prompt="錄音的環境聽起來是什麼樣？"
        case .overlap: task="asr_zh"; prompt="這段音訊有多位說話者，請依照開始說話的順序，分別寫出每個人說的話。"
        }
        let detail = input.mode == .keyword ? "「"+text+"」"+input.mode.rawValue : input.mode.rawValue
        w.nativeAnalyze(id,begin:start,task:task,question:prompt,label:detail+" · "+Clock.short(start))
        dismiss()
    }
}
struct BlackBearAudioSearch: View {
    let recordingID:UUID
    let initialStart:Double
    var initialTerm=""
    let play:(AudioEvidence)->Void
    @EnvironmentObject private var workspace:Workspace
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @State private var term=""
    @State private var start="0"
    @State private var scope=60.0
    @State private var usedTerm=""
    @State private var snapshot:AudioSearchProgress?
    @State private var task:Task<Void,Never>?
    @State private var stopped=false
    @State private var failure:String?
    @State private var saved=Set<UUID>()
    /// A start set by the app keeps its exact value while the field shows whole seconds.
    @State private var pinned:(text:String,seconds:Double)?
    private var startSeconds:Double? {
        if let pinned, pinned.text==start { return pinned.seconds }
        return AudioSearchWindow.seconds(from:start)
    }
    private func setStart(_ seconds:Double) {
        let text=Clock.short(seconds)
        pinned=(text,seconds)
        start=text
    }
    var body:some View {
        NavigationStack {
            Form {
                Section {
                    TextField("關鍵字",text:$term,prompt:Text("例如：鹿港、林小姐、API"))
                        .accessibilityIdentifier("audioSearch.term")
                    LabeledContent("起點") {
                        TextField("例如 02:10",text:$start)
                            .keyboardType(.numbersAndPunctuation)
                            .multilineTextAlignment(.trailing)
                            .accessibilityIdentifier("audioSearch.start")
                    }
                    Picker("查找範圍",selection:$scope) {
                        Text("這一段（約 6 秒）").tag(6.4)
                        Text("接下來 1 分鐘").tag(60.0)
                        Text("接下來 3 分鐘").tag(180.0)
                    }
                } header: {
                    Label("只聽原音，不搜尋逐字稿",systemImage:"ear")
                } footer: {
                    Text("每次找一個詞。原音留在手機；候選片段不是逐字引用，也不能證明某個詞沒說過。")
                }.disabled(task != nil)
                Section {
                    if task != nil {
                        if let progress=snapshot {
                            ProgressView(value:Double(progress.checked),total:Double(progress.total)) {
                                Text("已查 \(progress.checked)／\(progress.total) 段")
                            }
                        } else { ProgressView("正在開啟音檔…") }
                        Button("停止，保留已找到的片段",systemImage:"stop.circle") { task?.cancel() }
                    } else {
                        Button("用 BlackBear 聽原音",systemImage:"ear.and.waveform") { run() }
                            .disabled(startSeconds==nil || term.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty
                                      || !workspace.nativePackReady || workspace.working != nil)
                            .accessibilityIdentifier("audioSearch.run")
                    }
                    if let failure {
                        Text(failure).font(.footnote).foregroundStyle(.secondary)
                    }
                }
                if let progress=snapshot {
                    Section("「\(usedTerm)」候選片段") {
                        if let end=progress.scannedUntil {
                            Text("已聽範圍：" + Clock.range(progress.requestedStart, end))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if stopped { Text("已停止。取消後的音訊未查。").font(.footnote) }
                        if progress.unclear>0 {
                            Text("\(progress.unclear) 段無法判定或無聲。").font(.footnote).foregroundStyle(.secondary)
                        }
                        if progress.evidence.isEmpty,task==nil {
                            Text("已查範圍沒有找到候選，不代表原音沒說過。")
                        }
                        ForEach(progress.evidence) { item in
                            VStack(alignment:.leading,spacing:8) {
                                Text(Clock.range(item.interval.start, item.interval.end))
                                    .font(.subheadline.monospacedDigit())
                                Label(item.termInTranscript ? "問答和參考轉錄都命中" : "問答命中，尚待回聽",
                                      systemImage:item.termInTranscript ? "checkmark.circle" : "questionmark.circle")
                                    .font(.subheadline)
                                if let draft=item.transcript {
                                    Text("參考辨識：\(draft)").font(.caption).foregroundStyle(.secondary)
                                }
                                Button("回聽這段",systemImage:"play.circle") { play(item) }.disabled(task != nil)
                                Button(saved.contains(item.id) ? "已標記" : "標記到這份錄音",systemImage:"bookmark") {
                                    if workspace.saveAudioEvidence(recordingID,term:usedTerm,evidence:item) { saved.insert(item.id) }
                                    else { failure="這段無法儲存，請再試一次。" }
                                }.disabled(task != nil || saved.contains(item.id))
                            }.padding(.vertical,4).buttonStyle(.borderless)
                        }
                        if progress.evidence.count>1 {
                            Text("相鄰候選可能包含同一次提及，不應當成出現次數。")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if task==nil,let end=progress.scannedUntil,
                           end-progress.requestedStart>1.6,end<progress.fileEnd-0.02 {
                            Button("從這裡繼續找",systemImage:"forward") {
                                term=usedTerm
                                setStart(end-1.6)
                                run()
                            }
                        }
                    }
                }
            }
            .navigationTitle("在原音找關鍵字").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement:.confirmationAction) { Button("完成") { task?.cancel(); dismiss() } } }
        }
        .onAppear {
            setStart(initialStart)
            if term.isEmpty { term=initialTerm }
        }
        .onDisappear { task?.cancel() }
        .onChange(of:phase) { _, value in if value == .background { task?.cancel() } }
    }
    private func run() {
        guard let offset=startSeconds else { return }
        let word=String(NativeOptions.clean(term).trimmingCharacters(in:.whitespacesAndNewlines).prefix(48))
        let duration=scope
        snapshot=nil; stopped=false; failure=nil; saved=[]; usedTerm=word
        task=Task { @MainActor in
            defer { task=nil }
            do {
                try await workspace.scanKeyword(recordingID,term:word,start:offset,seconds:duration) { snapshot=$0 }
            } catch {
                if Task.isCancelled { stopped=true }
                else { failure=error.localizedDescription }
            }
        }
    }
}

struct BlackBearLiveSetup: View {
    var video = false
    var plain = false
    let go:(TaiwanCaptureProfile?, Bool, String?)->Void
    @EnvironmentObject private var workspace: Workspace
    @Environment(\.scenePhase) private var scenePhase
    @AppStorage("blackbear.capture.microphoneUID") private var microphoneID = ""
    @State private var front = false
    @Environment(\.dismiss) private var dismiss
    @AppStorage("blackbear.live.taiwanMode") private var storedMode=TaiwanSpeechMode.mandarinMixed.rawValue
    @AppStorage("blackbear.live.largeText") private var largeCaption=false
    @State private var words=""
    private var mode:TaiwanSpeechMode { TaiwanSpeechMode(rawValue:storedMode) ?? .mandarinMixed }
    var body:some View {
        NavigationStack {
            Form {
                microphoneSection
                if plain {
                    Section {
                        Text("只錄音、不顯示即時字幕，比較省電。儲存後可在錄音頁用 BlackBear 轉成逐字稿。")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                if !plain {
                Section {
                    Picker("語音場景",selection:$storedMode) {
                        ForEach(TaiwanSpeechMode.allCases) { choice in Text(choice.title).tag(choice.rawValue) }
                    }
                    .accessibilityIdentifier("taiwan.live.mode")
                    Text(mode.note).font(.callout).foregroundStyle(.secondary)
                    Toggle(isOn:$largeCaption) { Label("放大字幕",systemImage:"textformat.size") }
                } header: {
                    Label("BlackBear 離線字幕",systemImage:"captions.bubble")
                }
                Section {
                    TextField("例如：鹿港、臺北車站、OpenFormosa",text:$words,axis:.vertical)
                        .lineLimit(1...3)
                        .accessibilityIdentifier("taiwan.live.words")
                    BlackBearTermPresets(words:$words)
                } header: { Text("留給校稿的詞表（選填）") }
                  footer: { Text("僅保留作核對，不會把詞表套用到即時字幕或整份正式稿。") }
                Section {
                    if video {
                        Text("說話時，字幕會疊在畫面下方。字幕若暫時不可用，仍可繼續拍攝，儲存後再轉錄。影片原檔不會燒錄字幕。")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text("切換 App 或鎖定時繼續錄音，回到前景恢復即時台詞。需要補上背景時段，可在儲存後轉錄完整錄音。")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                }
            }
            .navigationTitle(plain ? "錄音" : (video ? "錄影＋字幕" : "即時聽寫")).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement:.cancellationAction) { Button("取消") { dismiss() } }
            }
            // The one action of this sheet, where the thumb is, as on the home screen.
            .safeAreaInset(edge: .bottom, spacing: 0) { startBar }
        }
        .onAppear { workspace.discoverMicrophones(video: video, forSetup: true) }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) { _ in
            workspace.discoverMicrophones(video: video)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { workspace.discoverMicrophones(video: video, forSetup: true) }
        }
        .background { if #available(iOS 26.0, *) { newerInputObserver } }
    }

    @available(iOS 26.0, *)
    private var newerInputObserver: some View {
        Color.clear.onReceive(NotificationCenter.default.publisher(for: AVAudioSession.availableInputsChangeNotification)) { _ in
            workspace.discoverMicrophones(video: video)
        }.accessibilityHidden(true)
    }

    private var startBar: some View {
        VStack(spacing: 0) {
            Divider()
            Button {
                let profile=TaiwanCaptureProfile(mode:mode,words:TermPreset.list(words).joined(separator:"、"))
                go(plain ? nil : profile, front, microphoneID.isEmpty ? nil : microphoneID)
                dismiss()
            } label: {
                Label(video ? "開始錄影" : "開始錄音", systemImage: video ? "video.fill" : "mic.fill")
                    .font(.headline)
                    .foregroundStyle(BearPalette.onAction)
                    .frame(maxWidth: .infinity, minHeight: 46)
            }
            .buttonStyle(.borderedProminent)
            .buttonBorderShape(.capsule)
            .disabled(missingMicrophone)
            .accessibilityLabel(video ? "開始錄影" : "開始錄音")
            .accessibilityIdentifier("capture.start")
            .padding(.horizontal, 18)
            .padding(.vertical, 8)
        }
        .background(.regularMaterial)
    }

    private var missingMicrophone: Bool {
        !microphoneID.isEmpty && !workspace.availableMicrophones.contains { $0.id == microphoneID }
    }

    private var microphoneSection: some View {
        Section {
            Picker(selection: $microphoneID) {
                Text("系統自動").tag("")
                ForEach(workspace.availableMicrophones) { mic in
                    Text(mic.name).tag(mic.id)
                }
                if missingMicrophone { Text("上次選的麥克風（未連接）").tag(microphoneID) }
            } label: {
                Label("麥克風", systemImage: "mic")
            }
            .pickerStyle(.menu)
            .accessibilityIdentifier("capture.microphone")
            if video {
                Picker(selection: $front) {
                    Text("後鏡頭").tag(false)
                    Text("前鏡頭").tag(true)
                } label: {
                    Label("鏡頭", systemImage: "camera")
                }
                .pickerStyle(.menu)
                .accessibilityIdentifier("video.camera")
            }
        } footer: {
            Text(missingMicrophone
                 ? "請重新連接麥克風，或改選「系統自動」再開始。"
                 : "只列出 iOS 可用的收音裝置。耳機必須支援麥克風輸入。")
        }
    }
}
#endif
