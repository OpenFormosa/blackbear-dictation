import AVFoundation
import CryptoKit
import Foundation

struct BlackBearExchange: Decodable {
    let schema: Int
    let engine: String
    let audio_sha256: String
    let language: String?
    let glossary: [String]?
    let rows: [Row]
    let findings: [Answer]?
    let replace_range: [Double]?
    struct Row: Decodable {
        let start: Double
        let end: Double
        let text: String
        let flagged: Bool?
        let speaker: String?
    }
    struct Answer: Decodable {
        let question: String
        let answer: String
        let start: Double?
    }
    enum Invalid: LocalizedError {
        case wrongEngine, wrongAudio, tooLarge, timestamps, crossingBoundary
        var errorDescription: String? {
            switch self {
            case .wrongEngine: return "這不是相容的 BlackBear 本機結果檔。"
            case .wrongAudio: return "結果檔和這份原音不是同一個檔案。請選擇相符的結果。"
            case .tooLarge: return "結果檔超過 20 MB。請先分段。"
            case .timestamps: return "結果檔有超出錄音範圍的時間戳。"
            case .crossingBoundary: return "新舊逐字稿切點不同。請用完整段落的起訖重跑，原稿沒有被改動。"
            }
        }
    }
    static func digest(_ file: URL) throws -> String {
        let f = try FileHandle(forReadingFrom: file)
        defer { try? f.close() }
        var h = SHA256()
        while let bytes = try f.read(upToCount: 1_048_576), !bytes.isEmpty {
            try Task.checkCancellation()
            h.update(data: bytes)
        }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }
    static func read(_ url: URL, for source: URL) async throws -> (answer: Self, cues: [Cue]) {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let f = try FileHandle(forReadingFrom: url)
        defer { try? f.close() }
        let data = try f.read(upToCount: 20_000_001) ?? Data()
        guard data.count <= 20_000_000 else { throw Invalid.tooLarge }
        let result = try JSONDecoder().decode(Self.self, from: data)
        guard result.schema == 1 && result.engine == "BlackBear-ASR" else { throw Invalid.wrongEngine }
        guard try digest(source) == result.audio_sha256.lowercased() else { throw Invalid.wrongAudio }
        let duration = try await AVURLAsset(url: source).load(.duration).seconds
        guard duration.isFinite,
              result.rows.allSatisfy({ $0.start.isFinite && $0.end.isFinite && $0.start >= 0 &&
                  $0.end > $0.start && $0.start < duration && $0.end <= duration + 0.08 }),
              (result.findings ?? []).allSatisfy({ x in x.start.map { $0.isFinite && $0 >= 0 && $0 < duration } ?? true })
        else { throw Invalid.timestamps }
        if let range = result.replace_range {
            guard range.count == 2 && range[0].isFinite && range[1].isFinite &&
                    range[0] >= 0 && range[1] > range[0] && range[1] <= duration + 0.08 &&
                    result.rows.allSatisfy({ $0.start >= range[0] - 0.001 && $0.end <= range[1] + 0.001 })
            else { throw Invalid.timestamps }
        }
        let cues = result.rows.sorted { $0.start < $1.start }.map {
            Cue(start: $0.start, end: min($0.end, duration), text: $0.text,
                speaker: $0.speaker, flagged: $0.flagged ?? false)
        }
        return (result, cues)
    }
}

extension Workspace {
    func audioForSharing(_ id: UUID) -> URL? { get(id).map { audioFile(for: $0) } }

    func importExchange(_ id: UUID, url: URL) async {
        guard working == nil, activeCapture == nil, let r = get(id) else { return }
        let source = audioFile(for: r)
        do {
            let package = try await Task.detached(priority: .userInitiated) {
                try await BlackBearExchange.read(url, for: source)
            }.value
            guard get(id) == r, working == nil, activeCapture == nil else {
                throw LocalAudioError.busy
            }
            let hasTranscript = !package.cues.isEmpty || (package.answer.replace_range == nil && (package.answer.findings ?? []).isEmpty)
            var combined = package.cues
            if hasTranscript, let range = package.answer.replace_range {
                let lo = range[0], hi = range[1]
                let overlaps = r.cues.filter { $0.end > lo + 0.001 && $0.start < hi - 0.001 }
                guard overlaps.allSatisfy({ $0.start >= lo - 0.001 && $0.end <= hi + 0.001 })
                else { throw BlackBearExchange.Invalid.crossingBoundary }
                let ids = Set(overlaps.map(\.id))
                combined += r.cues.filter { !ids.contains($0.id) }
                combined.sort { $0.start < $1.start }
            }
            if hasTranscript { try archiveTranscript(r) }
            update(id) {
                if hasTranscript {
                    $0.transcriptionRun=nil
                    $0.transcriptionSettings=nil
                    $0.cues = combined
                    $0.status = combined.isEmpty ? .noSpeech : .complete
                    $0.progressSeconds = combined.last?.end ?? 0
                    $0.engine = package.answer.replace_range == nil ? "BlackBear-ASR（匯入）" : "含 BlackBear-ASR 局部修訂"
                    $0.language = package.answer.language
                    $0.glossary = (package.answer.glossary ?? []).joined(separator: "、")
                }
                let sources = $0.cues
                let relinked = (package.answer.findings ?? []).map { n -> Finding in
                    let cue = n.start.flatMap { ts in sources.first(where: { $0.start <= ts && ts < $0.end }) }
                    return Finding(question: n.question, answer: n.answer, source: cue?.id, sourceTime: n.start)
                }
                $0.notes.append(contentsOf: relinked)
            }
        } catch { self.error = error.localizedDescription }
    }
}
