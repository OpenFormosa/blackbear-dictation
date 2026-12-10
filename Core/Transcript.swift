import Foundation

struct Cue: Codable, Identifiable, Equatable, Sendable {
    var id = UUID()
    let start: TimeInterval
    let end: TimeInterval
    var text: String
    var speaker: String? = nil
    var flagged = false

    var display: String { speaker.map { "\($0)：\(text)" } ?? text }
}

struct Recording: Codable, Identifiable, Equatable {
    var id = UUID()
    var title: String
    let audio: String
    var created = Date()
    var cues: [Cue] = []
    var progressSeconds: TimeInterval = 0
    var status: Status = .new
    var engine: String? = nil
    var language: String? = nil
    var glossary = ""
    var notes: [Finding] = []
    var transcriptionRun: UUID? = nil
    var transcriptionSettings: SavedTranscription? = nil
    var captureProfile: TaiwanCaptureProfile? = nil
    var containsVideo: Bool? = nil
    var livePreviewCues: [Cue]? = nil
    var livePreviewHadBackgroundGap: Bool? = nil
    /// Set when the recording came from the Apple Watch app.
    var watch: WatchOrigin? = nil
    var isVideo: Bool { containsVideo ?? ["mov", "m4v"].contains((audio as NSString).pathExtension.lowercased()) }
    var searchableCues: [Cue] { !cues.isEmpty || status == .noSpeech ? cues : (livePreviewCues ?? []) }
    enum Status: String, Codable { case recording, new, inProgress, interrupted, complete, noSpeech }
}
/// What the watch recognised before any correction on iPhone.
struct WatchOrigin: Codable, Equatable {
    /// "ctc+3gram" (BlackBear Flash CTC with the token 3-gram LM) or "ctc" (greedy).
    var decoder: String
    var watchText: String
    var greedyText: String
    var corrected = false
}

/// Exact prompt plus the UI choices that produced it. Optional on legacy metadata.
struct SavedTranscription: Codable, Equatable {
    let modelID: String
    let language: String
    let hotwords: String
    let punctuation: Bool
    let outputJSON: Bool
    let customInstruction: String
    let task: String
    let prompt: String
    var taiwanMode: TaiwanSpeechMode? = nil
    // Nil means the legacy fixed-window algorithm; old jobs keep exact resume behavior.
    var segmentation: TranscriptionSegmentation? = nil
    var usesLegacySessionHotwords: Bool {
        segmentation == nil && !TermPreset.list(hotwords).isEmpty && prompt.contains("可能出現的詞：")
    }
}

enum TranscriptionSegmentation: String, Codable {
    case pauseAwareV1
}

/// A bounded cut finder, not a speech/no-speech classifier. It never drops any samples
/// intentionally: the next window starts exactly at the committed cut.
enum PauseBoundary {
    static let sampleRate = 16_000
    static let maximumSeconds = 6.4
    static func readEnd(from start:TimeInterval, duration:TimeInterval) -> TimeInterval {
        let limit=min(start+maximumSeconds,duration)
        // Leave a usable last window instead of stranding a sub-frame tail.
        if duration>limit && duration-limit<=0.015 { return start+maximumSeconds-0.30 }
        return limit
    }
    static func cutSample(in pcm:[Float]) -> Int? {
        let frame = 320 // 20 ms, exact in media time at 16 kHz
        let count = pcm.count / frame
        guard count >= 315 else { return nil }
        var levels=[Double]()
        levels.reserveCapacity(count)
        for offset in stride(from:0,to:count*frame,by:frame) {
            var sum=0.0
            for sample in pcm[offset..<(offset+frame)] {
                guard sample.isFinite else { return nil }
                sum+=Double(sample)*Double(sample)
            }
            levels.append(sqrt(sum/Double(frame)))
        }
        let ordered=levels.sorted()
        let typical=ordered[count*4/5]
        // Avoid treating an entire low-volume recording as a pause.
        guard typical>=0.006 else { return nil }
        let threshold=max(0.00025,min(0.012,typical*0.14))
        // Search only toward the end. A cut needs 80 ms quiet on BOTH sides.
        for middle in stride(from:min(count-10,308),through:190,by:-1) {
            if levels[(middle-4)..<(middle+4)].allSatisfy({ $0<=threshold }) {
                return middle*frame
            }
        }
        return nil
    }
}

struct TranscriptDelta: Codable, Equatable, Sendable {
    let from: TimeInterval
    let to: TimeInterval
    let cue: Cue?
    var valid: Bool {
        guard from.isFinite, to.isFinite, from >= 0, to > from,
              to-from <= 6.401, to < 3_600_000 else { return false }
        return cue.map { $0.start == from && $0.end == to } ?? true
    }
    func apply(to r: inout Recording) -> Bool {
        guard valid, abs(from-r.progressSeconds) < 0.001 else { return false }
        if let cue { r.cues.append(cue) }
        r.progressSeconds = to
        return true
    }
}

struct Finding: Codable, Identifiable, Equatable {
    var id = UUID()
    let question: String
    let answer: String
    let source: UUID?
    var sourceTime: TimeInterval? = nil
    var sourceEnd: TimeInterval? = nil
}

enum TranscriptFormat: String, CaseIterable {
    case txt, srt, vtt, json
    static func time(_ seconds: TimeInterval, separator: String = ",") -> String {
        let n = Int((max(0, min(seconds.isFinite ? seconds : 0, 3_600_000)) * 1000).rounded())
        return String(format:"%02d:%02d:%02d%@%03d", n / 3_600_000, n / 60_000 % 60, n / 1000 % 60, separator, n % 1000)
    }
    func data(for r: Recording) throws -> Data {
        let cues = r.cues.filter { !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .sorted { $0.start < $1.start }
        if self == .json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            return try encoder.encode(cues)
        }
        let content: String
        switch self {
        case .srt, .vtt:
            let sep = self == .srt ? "," : "."
            // A cue longer than two subtitle lines becomes consecutive entries inside the cue's own time span.
            var paragraphs: [String] = []
            for c in cues {
                let body = c.display.replacingOccurrences(of: "\r", with: "").replacingOccurrences(of: "-->", with: "→")
                for page in SubtitlePages.timed(body, start: c.start, end: max(c.start + 0.1, c.end)) {
                    let escaped = self == .vtt ? page.text.replacingOccurrences(of: "&", with: "&amp;")
                        .replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;") : page.text
                    paragraphs.append("\(paragraphs.count + 1)\n\(Self.time(page.start, separator: sep)) --> \(Self.time(page.end, separator: sep))\n\(escaped)")
                }
            }
            content = (self == .vtt ? "WEBVTT\n\n" : "") + paragraphs.joined(separator: "\n\n") + "\n"
        default: content = cues.map(\.display).joined(separator: "\n") + "\n"
        }
        return Data(content.utf8)
    }
}

struct LocalLibrary: Sendable {
    let root: URL
    func audioURL(_ r: Recording) -> URL { root.appendingPathComponent(r.audio) }
    func makeRoot() throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var protectedRoot = root
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try protectedRoot.setResourceValues(values)
    }
    private func metadata(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString + ".json") }
    func write(_ r: Recording, allowWhileLocked: Bool = false) throws {
        let data = try JSONEncoder().encode(r)
        #if os(iOS) && !targetEnvironment(simulator)
        let options: Data.WritingOptions = allowWhileLocked ? [.atomic, .completeFileProtectionUntilFirstUserAuthentication] : .atomic
        #else
        let options: Data.WritingOptions = .atomic
        #endif
        try data.write(to: metadata(r.id), options: options)
    }
    func all() throws -> [Recording] {
        try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url),
                      var r = try? JSONDecoder().decode(Recording.self, from: data),
                      r.audio == URL(fileURLWithPath: r.audio).lastPathComponent else { return nil }
                if r.status == .inProgress || r.status == .interrupted { recoverDeltas(&r) }
                if [.inProgress, .recording].contains(r.status) { r.status = .interrupted }
                return r
            }.sorted { $0.created > $1.created }
    }
    private func journal(_ id: UUID, _ run: UUID) -> URL {
        root.appendingPathComponent(id.uuidString+".journal",isDirectory:true)
            .appendingPathComponent(run.uuidString,isDirectory:true)
    }
    func writeDelta(_ d: TranscriptDelta, recording id: UUID, run: UUID) throws {
        guard d.valid else { throw CocoaError(.fileWriteUnknown) }
        let dir=journal(id,run)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        // One atomically replaced file per completed window. A crash cannot tear a line.
        let stamp=Int64((d.from*1000).rounded())
        let leaf=String(format:"%012lld.delta",stamp)
        try JSONEncoder().encode(d).write(to:dir.appendingPathComponent(leaf),options:.atomic)
    }
    private func recoverDeltas(_ r: inout Recording) {
        guard let run=r.transcriptionRun,
              let files=try? FileManager.default.contentsOfDirectory(at:journal(r.id,run),includingPropertiesForKeys:nil) else { return }
        let decoder=JSONDecoder()
        for file in files.filter({ $0.pathExtension=="delta" }).sorted(by:{ $0.lastPathComponent < $1.lastPathComponent }) {
            guard let data=try? Data(contentsOf:file), let delta=try? decoder.decode(TranscriptDelta.self,from:data)
            else { break }
            // These entries are already in a compacted snapshot; it is safe even
            // if the process was killed after writing it but before cleanup.
            if delta.to <= r.progressSeconds { continue }
            if !delta.apply(to:&r) { break }
        }
    }
    func clearDeltas(_ id: UUID, run: UUID?) {
        if let run { try? FileManager.default.removeItem(at:journal(id,run)) }
    }

    private func revisionURL(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString + ".previous") }
    func writeRevision(_ r: Recording) throws {
        try JSONEncoder().encode(r).write(to: revisionURL(r.id), options: .atomic)
    }
    func revision(_ id: UUID) -> Recording? {
        guard let data = try? Data(contentsOf: revisionURL(id)),
              let saved = try? JSONDecoder().decode(Recording.self, from: data),
              saved.id == id else { return nil }
        return saved
    }
    func remove(_ r: Recording) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: audioURL(r).path) { try fm.removeItem(at: audioURL(r)) }
        if fm.fileExists(atPath: revisionURL(r.id).path) { try fm.removeItem(at: revisionURL(r.id)) }
        if fm.fileExists(atPath: metadata(r.id).path) { try fm.removeItem(at: metadata(r.id)) }
        try? fm.removeItem(at:root.appendingPathComponent(r.id.uuidString+".journal",isDirectory:true))
    }
}

enum PlaybackTime {
    static func clamped(_ seconds: TimeInterval, duration: TimeInterval) -> TimeInterval {
        let position = seconds.isFinite ? max(0, seconds) : 0
        return duration.isFinite && duration > 0 ? min(position, duration) : position
    }
}

extension Recording {
    func reviewCues(matching query: String, flaggedOnly: Bool) -> [Cue] {
        let term = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return cues.filter {
            (!flaggedOnly || $0.flagged) && (term.isEmpty || $0.display.localizedStandardContains(term))
        }
    }
}


struct PlaybackCueIndex {
    private let cues: [Cue]
    private let maxEnd: [TimeInterval]

    init(_ cues: [Cue]) {
        let sorted=cues.sorted { $0.start < $1.start }
        self.cues=sorted
        var end=0.0
        maxEnd=sorted.map { c in end=max(end,c.end); return end }
    }

    func cue(at position: TimeInterval) -> UUID? {
        guard position.isFinite else { return nil }
        var lo=0, hi=cues.count
        while lo<hi {
            let middle=(lo+hi)/2
            if cues[middle].start<=position { lo=middle+1 } else { hi=middle }
        }
        var i=lo-1
        while i>=0 && maxEnd[i]>position {
            let c=cues[i]
            if position<c.end { return c.id }
            i-=1
        }
        return nil
    }
}

/// Reusable terms stay on device. Prepared prompts retain at most ten unique entries.
struct TermPreset: Codable, Equatable, Identifiable {
    var id=UUID()
    let name:String
    let words:String
    static func list(_ value:String) -> [String] {
        var seen=Set<String>()
        return Array(value.components(separatedBy:CharacterSet(charactersIn:"、,，;；\n"))
            .map { String($0.trimmingCharacters(in:.whitespacesAndNewlines).prefix(80)) }
            .filter { !$0.isEmpty && seen.insert($0.folding(options:[.caseInsensitive,.widthInsensitive],locale:nil)).inserted }
            .prefix(10))
    }
    static func merge(_ first:String,_ second:String)->String { list(first+"、"+second).joined(separator:"、") }
    static func appendSegmentHint(to prompt:String, selectedWords:String, explicitlySelected:Bool) -> String {
        guard explicitlySelected else { return prompt }
        let terms=list(selectedWords)
        guard !terms.isEmpty else { return prompt }
        return prompt+"可能出現的詞："+terms.joined(separator:"、")+"。只寫原音裡確實說出的詞。"
    }
    static func appears(_ word:String,in text:String)->Bool {
        let folded=word.folding(options:[.caseInsensitive,.widthInsensitive],locale:nil)
        let input=text.folding(options:[.caseInsensitive,.widthInsensitive],locale:nil)
        guard !folded.isEmpty else { return false }
        if folded.utf8.allSatisfy({ $0<128 }) {
            let escaped=NSRegularExpression.escapedPattern(for:folded)
            return input.range(of:"(?<![a-z0-9])"+escaped+"(?![a-z0-9])",options:.regularExpression) != nil
        }
        return input.contains(folded)
    }
}


enum TaiwanSpeechMode: String, CaseIterable, Codable, Identifiable, Hashable, Sendable {
    case mandarinMixed, taigiMandarin, automatic
    var id:String { rawValue }
    var language:String {
        switch self {
        case .mandarinMixed: "zh"
        case .taigiMandarin: "nan"
        case .automatic: "auto"
        }
    }
    var title:String {
        switch self {
        case .mandarinMixed: "台灣華語・中英混講"
        case .taigiMandarin: "台語 → 華語字幕"
        case .automatic: "不確定語言"
        }
    }
    var guidance:String {
        switch self {
        case .mandarinMixed: "華語用台灣繁體中文，英文術語保留原文。"
        case .taigiMandarin: "把台語語意寫成台灣繁體華語字幕，不輸出台羅。"
        case .automatic: ""
        }
    }
    var note:String {
        switch self {
        case .mandarinMixed: "適合研究訪談、課堂和台灣職場。保留原話中確實說出的英文。"
        case .taigiMandarin: "適合台語訪談和口述歷史。輸出是華語字幕，不是台語漢字逐字稿或台羅。"
        case .automatic: "不確定音檔語言時可先試用；輸出語言和專名仍需回聽核對。"
        }
    }
}

struct TaiwanCaptureProfile: Codable, Equatable, Sendable {
    let mode:TaiwanSpeechMode
    let words:String
}

struct TermHit: Identifiable, Equatable {
    let term:String
    let count:Int
    var id:String { term }
}

extension Recording {
    var taiwanOutputNote:String? {
        if let saved=transcriptionSettings {
            if !saved.customInstruction.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty { return "自訂提示詞" }
            if let mode=saved.taiwanMode,mode.language==saved.language { return mode.title }
            return saved.language=="nan" ? "台語 → 華語字幕" : nil
        }
        if (status == .new || status == .recording),let mode=captureProfile?.mode { return mode.title }
        return language=="nan" && engine=="BlackBear 裝置端" ? "台語 → 華語字幕" : nil
    }

    /// Metadata speaker names do not count as words heard in the recording.
    func termHitCounts() -> [TermHit] {
        let terms=TermPreset.list(glossary)
        guard !terms.isEmpty else { return [] }
        var counts=Array(repeating:0,count:terms.count)
        for cue in cues {
            for (index,term) in terms.enumerated()
                where TermPreset.appears(term,in:cue.text) {
                counts[index]+=1
            }
        }
        return zip(terms,counts).map { TermHit(term:$0.0,count:$0.1) }
    }
}


struct AudioSearchWindow: Equatable, Sendable {
    let start:Double
    let end:Double
    static func seconds(from value:String)->Double? {
        let fields=value.trimmingCharacters(in:.whitespacesAndNewlines).split(separator:":",omittingEmptySubsequences:false)
        guard (1...3).contains(fields.count) else { return nil }
        var sum=0.0
        for (i,field) in fields.enumerated() {
            guard let n=Double(field),n.isFinite,n>=0,n<=3_600_000,
                  i==0 || n<60, i==fields.count-1 || n.rounded(.down)==n else { return nil }
            sum=sum*60+n
        }
        return sum<3_600_000 ? sum : nil
    }
    static func plan(start:Double,seconds:Double,duration:Double)->[Self] {
        guard start.isFinite,seconds.isFinite,duration.isFinite,start>=0,start<duration,
              duration<3_600_000,seconds>0,seconds<=180 else { return [] }
        let limit=min(duration,start+seconds)
        var windows=[Self](), next=start
        while next<limit {
            let end=min(limit,next+6.4)
            if end-next<0.02 { break }
            windows.append(Self(start:next,end:end))
            if end>=limit-0.001 { break }
            next+=4.8
        }
        return windows
    }
}

enum AudioKeywordVerdict: Equatable {
    case yes, no, unclear
    static func parse(_ raw:String)->Self {
        let trim=CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn:#"。.!！；;：:「」"『』、，,（）()"#))
        let word=raw.trimmingCharacters(in:trim)
        if ["有","有提到","有說到"].contains(word) { return .yes }
        if ["沒有","没有","未提到","沒提到","没提到"].contains(word) { return .no }
        return .unclear
    }
}

struct AudioEvidence: Identifiable, Equatable, Sendable {
    let id=UUID()
    let interval:AudioSearchWindow
    let transcript:String?
    let termInTranscript:Bool
}

struct AudioSearchProgress {
    let requestedStart:Double
    let requestedEnd:Double
    let fileEnd:Double
    let total:Int
    var checked=0
    var unclear=0
    var evidence=[AudioEvidence]()
    var scannedUntil:Double?
}

/// Live preview only: row times identify audio windows, not word-level alignment.
/// Layout only. The source cue owns the timestamp; no sentence-level timings are invented.
enum SubtitleDialogue {
    static func lines(_ text: String) -> [String] {
        let endMarks: Set<Character> = ["。", "！", "？", "!", "?", "…"]
        let closers: Set<Character> = ["」", "』", "”", "’", "）", ")", "》", "】"]
        var result: [String] = [], line = ""
        var ended = false
        func flush() {
            let value = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty { result.append(value) }
            line = ""; ended = false
        }
        for c in text {
            if c.isNewline { flush(); continue }
            if ended && !endMarks.contains(c) && !closers.contains(c) {
                if c.isWhitespace { continue }
                flush()
            }
            line.append(c)
            if endMarks.contains(c) { ended = true }
        }
        flush()
        return result
    }
}

/// Film subtitles for a finished cue: at most two lines per page and `lineUnits` per line (a CJK character is one
/// unit, a Latin letter or digit half), so nothing is cut off on screen. A cue too long for one page is shown as
/// several pages that divide the cue's own time span in proportion to their length; the cue's start and end are
/// kept exactly, and the pages together hold every character of the cue.
enum SubtitlePages {
    static let lineUnits = 16.0
    static let linesPerPage = 2

    struct Page: Equatable {
        let start: TimeInterval
        let end: TimeInterval
        let text: String
    }

    private struct Atom {
        var text: String
        var space: Bool
    }

    private static let attachLeft: Set<Character> = ["，", "。", "、", "！", "？", "；", "：", "」", "』", "）", "》", "】",
        "〉", "…", "～", ",", ".", "!", "?", ";", ":", ")", "]", "}", "%", "”", "’"]
    private static let openers: Set<Character> = ["「", "『", "（", "《", "【", "〈", "“", "‘", "(", "[", "{"]
    private static let clauseEnds: Set<Character> = ["，", "、", "；", "：", "。", "！", "？", "…", ",", ";", ":", ".", "!", "?"]

    static func units(_ c: Character) -> Double {
        guard let v = c.unicodeScalars.first?.value else { return 0.5 }
        // East Asian wide and fullwidth forms, CJK punctuation and emoji.
        if (0x1100...0x115F).contains(v) || (0x2010...0x2027).contains(v) || (0x2E80...0xA4CF).contains(v) ||
            (0xAC00...0xD7A3).contains(v) || (0xF900...0xFAFF).contains(v) || (0xFE30...0xFE4F).contains(v) ||
            (0xFF00...0xFF60).contains(v) || (0xFFE0...0xFFE6).contains(v) || v >= 0x1F300 { return 1 }
        return 0.5
    }

    static func width(_ s: some StringProtocol) -> Double { s.reduce(0) { $0 + units($1) } }

    /// Subtitle lines for `text`, each at most `limit` units, with the sentence each line belongs to.
    private static func placed(_ text: String, limit: Double) -> [(text: String, sentence: Int)] {
        var out: [(text: String, sentence: Int)] = []
        for (n, sentence) in SubtitleDialogue.lines(text).enumerated() {
            let lines = wrap(atoms(sentence, limit: limit), limit: limit)
            for line in lines {
                // A one-line sentence shares the previous line when it fits, so quick replies do not flicker.
                if lines.count == 1, let last = out.last, width(last.text) + width(line) + 0.5 <= limit {
                    let narrow = last.text.last.map { units($0) < 1 } == true && line.first.map { units($0) < 1 } == true
                    out[out.count - 1] = (last.text + (narrow ? " " : "") + line, n)
                } else {
                    out.append((line, n))
                }
            }
        }
        return out
    }

    static func lines(_ text: String, limit: Double = lineUnits) -> [String] { placed(text, limit: limit).map(\.text) }

    /// Two lines per page; a two-line sentence is not split across pages when it can start a page of its own.
    static func pages(_ text: String, limit: Double = lineUnits) -> [String] {
        let all = placed(text, limit: limit)
        var pages: [[String]] = []
        var i = 0
        while i < all.count {
            if let open = pages.last, open.count < linesPerPage,
               !(i + 1 < all.count && all[i + 1].sentence == all[i].sentence && (i == 0 || all[i - 1].sentence != all[i].sentence)) {
                pages[pages.count - 1].append(all[i].text)
            } else {
                pages.append([all[i].text])
            }
            i += 1
        }
        return pages.map { $0.joined(separator: "\n") }
    }

    /// Pages of one cue with their display times inside [start, end].
    static func timed(_ text: String, start: TimeInterval, end: TimeInterval, limit: Double = lineUnits) -> [Page] {
        let texts = pages(text, limit: limit)
        guard texts.count > 1, end > start else { return texts.map { Page(start: start, end: end, text: $0) } }
        let weights = texts.map { max(1, width($0.filter { !$0.isNewline })) }
        let total = weights.reduce(0, +)
        var result: [Page] = [], used = 0.0
        for (i, page) in texts.enumerated() {
            let from = start + (end - start) * used / total
            used += weights[i]
            let to = i == texts.count - 1 ? end : start + (end - start) * used / total
            result.append(Page(start: from, end: to, text: page))
        }
        return result
    }

    /// The page of a cue to show at `position` (clamped into the cue).
    static func page(_ text: String, start: TimeInterval, end: TimeInterval, at position: TimeInterval) -> String? {
        let all = timed(text, start: start, end: end)
        return (all.first { position < $0.end } ?? all.last)?.text
    }

    private static func atoms(_ sentence: String, limit: Double) -> [Atom] {
        var atoms: [Atom] = [], word = "", prefix = ""
        var space = false, prefixSpace = false
        func add(_ text: String, _ leading: Bool) {
            atoms.append(Atom(text: prefix + text, space: prefix.isEmpty ? leading : prefixSpace))
            prefix = ""; prefixSpace = false
        }
        func flush() { if !word.isEmpty { add(word, space); word = ""; space = false } }
        for c in sentence {
            if c.isWhitespace { flush(); space = true; continue }
            if attachLeft.contains(c) && !space && prefix.isEmpty {
                if !word.isEmpty { word.append(c); continue }
                if !atoms.isEmpty { atoms[atoms.count - 1].text.append(c); continue }
            }
            if openers.contains(c) && word.isEmpty {
                // An opening quote or bracket never ends a line: it travels with what follows.
                if prefix.isEmpty { prefixSpace = space }
                prefix.append(c); space = false
                continue
            }
            if units(c) >= 1 {
                flush()
                add(String(c), space)
                space = false
            } else {
                if word.isEmpty && !prefix.isEmpty { word = prefix; prefix = "" }
                word.append(c)
            }
        }
        flush()
        if !prefix.isEmpty { atoms.append(Atom(text: prefix, space: prefixSpace)) }
        // A single word wider than a line (a URL, a long number) is the only thing ever split mid-word.
        return atoms.flatMap { atom -> [Atom] in
            guard width(atom.text) > limit else { return [atom] }
            var pieces: [Atom] = [], piece = ""
            for c in atom.text {
                if !piece.isEmpty && width(piece) + units(c) > limit {
                    pieces.append(Atom(text: piece, space: pieces.isEmpty && atom.space)); piece = ""
                }
                piece.append(c)
            }
            pieces.append(Atom(text: piece, space: pieces.isEmpty && atom.space))
            return pieces
        }
    }

    private static func span(_ atoms: ArraySlice<Atom>) -> Double {
        var w = 0.0
        for (i, a) in zip(atoms.indices, atoms) { w += width(a.text) + (i > atoms.startIndex && a.space ? 0.5 : 0) }
        return w
    }

    private static func render(_ atoms: ArraySlice<Atom>) -> String {
        var s = ""
        for (i, a) in zip(atoms.indices, atoms) { s += (i > atoms.startIndex && a.space ? " " : "") + a.text }
        return s
    }

    /// The fewest lines that fit, split where the lines come out even, preferring breaks after punctuation, then at
    /// spaces, and only then between two CJK characters.
    private static func wrap(_ atoms: [Atom], limit: Double) -> [String] {
        guard !atoms.isEmpty else { return [] }
        let n = atoms.count
        if span(atoms[...]) <= limit { return [render(atoms[...])] }
        var widths = [[Double]](repeating: [Double](repeating: .infinity, count: n + 1), count: n + 1)
        for i in 0..<n {
            for j in (i + 1)...n {
                let w = span(atoms[i..<j])
                if w > limit { break }
                widths[i][j] = w
            }
        }
        func penalty(_ j: Int) -> Double {
            guard j < n else { return 0 }
            if atoms[j - 1].text.last.map({ clauseEnds.contains($0) }) == true { return 0 }
            return atoms[j].space ? 3 : 12
        }
        let target = span(atoms[...]) / Double(max(2, Int((span(atoms[...]) / limit).rounded(.up))))
        for k in max(2, Int((span(atoms[...]) / limit).rounded(.up)))...n {
            // cost[m][j]: best cost of the first j atoms in m lines; from[m][j]: where line m starts.
            var cost = [[Double]](repeating: [Double](repeating: .infinity, count: n + 1), count: k + 1)
            var from = [[Int]](repeating: [Int](repeating: -1, count: n + 1), count: k + 1)
            cost[0][0] = 0
            let aim = k == max(2, Int((span(atoms[...]) / limit).rounded(.up))) ? target : span(atoms[...]) / Double(k)
            for m in 1...k {
                for j in 1...n {
                    for i in 0..<j where cost[m - 1][i] < .infinity && widths[i][j] < .infinity {
                        let c = cost[m - 1][i] + (aim - widths[i][j]) * (aim - widths[i][j]) + penalty(j)
                        if c < cost[m][j] { cost[m][j] = c; from[m][j] = i }
                    }
                }
            }
            guard cost[k][n] < .infinity else { continue }
            var cuts: [Int] = [], j = n
            for m in stride(from: k, to: 0, by: -1) { cuts.append(j); j = from[m][j] }
            var lines: [String] = [], begin = 0
            for cut in cuts.reversed() { lines.append(render(atoms[begin..<cut])); begin = cut }
            return lines
        }
        return atoms.map(\.text)
    }
}

struct LiveTranscriptFeed: Equatable {
    struct Segment: Identifiable, Equatable {
        let start: TimeInterval
        let end: TimeInterval
        let text: String
        var id: TimeInterval { start }
    }

    enum Notice: Equatable { case lagging, stopped }

    private(set) var segments: [Segment] = []
    private(set) var current: Segment?
    private(set) var draft = ""
    private(set) var notice: Notice?
    private var origin: TimeInterval = 0
    private var previous = ""
    private var acceptedEnd: TimeInterval = 0
    /// Untrimmed prefix for the model's two-pass agreement check.
    private var stable = ""

    mutating func receive(_ hypothesis: String, at start: TimeInterval, through end: TimeInterval? = nil, closesWindow: Bool) {
        if start != origin { advance(to: start) }
        let clean = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        let preview = ["（沒有語音）", "(沒有語音)", "（没有语音）", "(没有语音)"].contains(clean) ? "" : clean
        let agreement = String(zip(previous, preview).prefix { $0.0 == $0.1 }.map { $0.0 })
        if agreement.hasPrefix(stable), agreement.count > stable.count {
            stable = agreement
            acceptedEnd = max(start + 0.1, end ?? start + 6.4)
        }
        previous = preview
        if closesWindow {
            seal()
        } else {
            if !stable.isEmpty { current = Segment(start: start, end: acceptedEnd, text: stable.trimmingCharacters(in: .whitespacesAndNewlines)) }
            draft = preview.hasPrefix(stable)
                ? String(preview.dropFirst(stable.count)).trimmingCharacters(in: .whitespacesAndNewlines) : ""
        }
        notice = nil
    }

    mutating func advance(to start: TimeInterval, lagging: Bool = false) {
        seal()
        origin = start
        if lagging { notice = .lagging }
    }

    mutating func stopPreview() {
        seal()
        notice = .stopped
    }

    private mutating func seal() {
        let text = stable.trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty, segments.last?.start != origin {
            segments.append(Segment(start: origin, end: acceptedEnd, text: text))
        }
        current = nil
        previous = ""
        stable = ""
        acceptedEnd = 0
        draft = ""
    }

    /// Film overlay keeps only the active tail. The chronological feed always retains the full text.
    func cameraLine(at seconds: TimeInterval) -> String? {
        guard notice != .stopped else { return nil }
        if let current {
            let latest = !draft.isEmpty && previous.hasPrefix(stable) ? previous : current.text
            return Self.shortLine(latest)
        }
        if !draft.isEmpty { return Self.shortLine(draft) }
        if let last = segments.last, seconds <= last.end + 1.4 { return Self.shortLine(last.text) }
        return nil
    }

    func savedCues() -> [Cue] {
        (segments + [current].compactMap { $0 }).map { Cue(start: $0.start, end: $0.end, text: $0.text) }
    }

    static func shortLine(_ text: String) -> String {
        guard text.count > 48 else { return text }
        let tail = String(text.suffix(48))
        // Avoid starting mid-word when a Latin word crosses the cutoff; do not discard an all-CJK line.
        let before = text.dropLast(48).last
        if before?.isASCII == true, before?.isLetter == true,
           tail.first?.isASCII == true, tail.first?.isLetter == true,
           let space = tail.firstIndex(of: " "), tail.distance(from: space, to: tail.endIndex) >= 24 {
            return String(tail[tail.index(after: space)...])
        }
        return tail
    }


}
