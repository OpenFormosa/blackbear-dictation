import CryptoKit
import Foundation

/// One Apple Watch dictation on its way to iPhone. The audio travels with `WCSession.transferFile`;
/// this travels as that transfer's metadata (a property-list dictionary). Shared by the watch and iPhone targets.
///
/// Version 1 (short dictations, up to 10.5 s) carries the transcript in the metadata. Version 2 (dictations of any
/// length up to `maxDuration`) keeps the metadata small and carries the transcript inside the WAV itself, in a
/// `bbtx` chunk after the audio (`WatchWAV`), so a long transcript never has to fit in WatchConnectivity metadata
/// and the audio's SHA-256 covers it too.
struct WatchPacket: Equatable {
    static let kind = "blackbear.watch/1"
    static let longKind = "blackbear.watch/2"
    static let ackKind = "blackbear.watch.ack/1"
    /// Version 1 limits.
    static let maxShortDuration = 10.5
    static let maxText = 2_000
    /// Version 2 limits: the watch stops a dictation at 2 hours.
    static let maxDuration = 2 * 3_600 + 10.0
    static let maxLongText = 200_000
    static let maxSegments = 50_000

    struct Segment: Equatable {
        var start: Double
        var end: Double
        var text: String
    }

    let id: UUID
    let created: Date
    let duration: Double
    /// What the watch showed: CTC + 3-gram beam search when the LM is bundled.
    let text: String
    /// Plain greedy CTC, kept so the phone can show what the LM changed.
    let greedyText: String
    let decoder: String
    let segments: [Segment]
    let audioSHA256: String
    /// Version 2: text, greedy text and segments are in the WAV's `bbtx` chunk, not in the metadata.
    let transcriptInAudio: Bool

    init(id: UUID = UUID(), created: Date = Date(), duration: Double, text: String, greedyText: String,
         decoder: String, segments: [Segment], audioSHA256: String, transcriptInAudio: Bool = false) {
        self.id = id; self.created = created; self.duration = duration; self.text = text
        self.greedyText = greedyText; self.decoder = decoder; self.segments = segments; self.audioSHA256 = audioSHA256
        self.transcriptInAudio = transcriptInAudio
    }

    /// `created` is seconds since 2001 (Date's own representation), so it survives the round trip exactly.
    var metadata: [String: Any] {
        if transcriptInAudio {
            return ["kind": Self.longKind, "id": id.uuidString, "created": created.timeIntervalSinceReferenceDate,
                    "duration": duration, "decoder": decoder, "audioSHA256": audioSHA256]
        }
        return ["kind": Self.kind, "id": id.uuidString, "created": created.timeIntervalSinceReferenceDate, "duration": duration,
                "text": text, "greedyText": greedyText, "decoder": decoder,
                "segmentTimes": segments.flatMap { [$0.start, $0.end] }, "segmentTexts": segments.map(\.text),
                "audioSHA256": audioSHA256]
    }

    /// Validates everything the phone will store. Unknown or malformed transfers are ignored, not imported.
    init?(metadata m: [String: Any]) {
        guard let kind = m["kind"] as? String, kind == Self.kind || kind == Self.longKind,
              let raw = m["id"] as? String, let id = UUID(uuidString: raw),
              let created = (m["created"] as? NSNumber)?.doubleValue, created.isFinite,
              let duration = (m["duration"] as? NSNumber)?.doubleValue, duration.isFinite, duration > 0,
              let decoder = m["decoder"] as? String, ["ctc", "ctc+3gram"].contains(decoder),
              let sha = m["audioSHA256"] as? String, sha.count == 64,
              sha.allSatisfy({ $0.isHexDigit && !$0.isUppercase }) else { return nil }
        if kind == Self.longKind {
            guard duration <= Self.maxDuration else { return nil }
            self.init(id: id, created: Date(timeIntervalSinceReferenceDate: created), duration: duration, text: "",
                      greedyText: "", decoder: decoder, segments: [], audioSHA256: sha, transcriptInAudio: true)
            return
        }
        guard duration <= Self.maxShortDuration,
              let text = m["text"] as? String, text.count <= Self.maxText,
              let greedy = m["greedyText"] as? String, greedy.count <= Self.maxText,
              let times = (m["segmentTimes"] as? [NSNumber])?.map(\.doubleValue),
              let texts = m["segmentTexts"] as? [String],
              times.count == texts.count * 2, texts.count <= 64,
              let segments = Self.checked(times: times, texts: texts, duration: duration, maxText: Self.maxText)
        else { return nil }
        self.init(id: id, created: Date(timeIntervalSinceReferenceDate: created), duration: duration, text: text,
                  greedyText: greedy, decoder: decoder, segments: segments, audioSHA256: sha)
    }

    /// Segments in order, inside the recording, each at most 6.4 s; nil if any is not.
    private static func checked(times: [Double], texts: [String], duration: Double, maxText: Int) -> [Segment]? {
        guard times.count == texts.count * 2 else { return nil }
        var segments: [Segment] = []
        segments.reserveCapacity(texts.count)
        var previousEnd = 0.0
        for (i, segmentText) in texts.enumerated() {
            let start = times[2 * i], end = times[2 * i + 1]
            guard start.isFinite, end.isFinite, start >= previousEnd - 1e-6, start < end, end <= duration + 1e-6,
                  end - start <= 6.4 + 1e-6, segmentText.count <= maxText else { return nil }
            segments.append(Segment(start: start, end: end, text: segmentText))
            previousEnd = end
        }
        return segments
    }

    /// What version 2 keeps in the WAV's `bbtx` chunk (JSON).
    struct Transcript: Codable, Equatable {
        var text: String
        var greedyText: String
        /// start, end pairs in seconds, as in version 1 metadata.
        var segmentTimes: [Double]
        var segmentTexts: [String]
    }

    var transcript: Transcript {
        Transcript(text: text, greedyText: greedyText, segmentTimes: segments.flatMap { [$0.start, $0.end] },
                   segmentTexts: segments.map(\.text))
    }

    /// A version 2 packet completed with the transcript read from its audio; nil if the transcript is not valid.
    func with(_ t: Transcript) -> WatchPacket? {
        guard transcriptInAudio, t.text.count <= Self.maxLongText, t.greedyText.count <= Self.maxLongText,
              t.segmentTexts.count <= Self.maxSegments,
              let segments = Self.checked(times: t.segmentTimes, texts: t.segmentTexts, duration: duration,
                                          maxText: Self.maxText) else { return nil }
        return WatchPacket(id: id, created: created, duration: duration, text: t.text, greedyText: t.greedyText,
                           decoder: decoder, segments: segments, audioSHA256: audioSHA256, transcriptInAudio: true)
    }

    static func ack(_ id: UUID) -> [String: Any] { ["kind": ackKind, "id": id.uuidString] }

    static func ackID(_ info: [String: Any]) -> UUID? {
        guard info["kind"] as? String == ackKind, let raw = info["id"] as? String else { return nil }
        return UUID(uuidString: raw)
    }

    static func digest(_ file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while let bytes = try handle.read(upToCount: 1_048_576), !bytes.isEmpty { hash.update(data: bytes) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Split CTC tokens into caption segments at pauses, each at most `maxSegment` seconds, so the phone can
    /// correct one ≤ 6.4 s window at a time. `frames[i]` is the 20 ms frame where token i was emitted; the causal
    /// encoder emits slightly after the speech, so each segment starts a little before its first token.
    static func segments(tokens: [Int], frames: [Int], bytes: (Int) -> Data, duration: Double,
                         frameSeconds: Double = 0.02, pause: Double = 0.5, maxSegment: Double = 6.0) -> [Segment] {
        guard !tokens.isEmpty, tokens.count == frames.count, duration > 0 else { return [] }
        var groups: [[Int]] = [[0]]
        for i in 1..<tokens.count {
            let gap = Double(frames[i] - frames[i - 1]) * frameSeconds
            let span = Double(frames[i] - frames[groups[groups.count - 1][0]]) * frameSeconds
            // Never cut inside a UTF-8 character that byte-level BPE spread over several tokens: a token that starts
            // with a continuation byte stays with the one before. Only the cut point matters, so one malformed
            // character the model emitted cannot keep the rest of a long dictation in a single segment.
            let boundary = bytes(tokens[i]).first.map { $0 & 0xC0 != 0x80 } ?? true
            if boundary && (gap >= pause || span >= maxSegment - 0.7) { groups.append([i]) }
            else { groups[groups.count - 1].append(i) }
        }
        var result: [Segment] = []
        for (n, group) in groups.enumerated() {
            let data = group.reduce(into: Data()) { $0.append(bytes(tokens[$1])) }
            let text = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            var start = max(0, Double(frames[group[0]]) * frameSeconds - 0.4)
            var end = min(duration, Double(frames[group[group.count - 1]]) * frameSeconds + 0.3)
            if let previous = result.last { start = max(start, previous.end) }
            if n + 1 < groups.count { end = min(end, max(start + 0.02, Double(frames[groups[n + 1][0]]) * frameSeconds - 0.4)) }
            end = min(end, start + 6.4)
            guard end > start else { continue }
            result.append(Segment(start: start, end: end, text: text))
        }
        return result
    }
}

/// The watch's recording file: 16-bit mono PCM WAV, written while recording. The header's sizes are refreshed every
/// few seconds, so a recording cut short (the app ended, the battery ran out) still opens; `repair` fixes the rest.
/// Version 2 packets add the transcript as a `bbtx` chunk after the audio; players skip chunks they do not know.
enum WatchWAV {
    static let transcriptChunk = "bbtx"
    static let headerBytes = 44
    /// A transcript chunk larger than this is not read.
    static let maxTranscriptBytes = 8 << 20

    /// Writes samples as they are recorded; readers see them as soon as `append` returns.
    final class Writer {
        private let handle: FileHandle
        private let rate: Int
        private(set) var samples = 0
        private var unsynced = 0

        init(url: URL, rate: Int) throws {
            guard FileManager.default.createFile(atPath: url.path, contents: WatchWAV.header(rate: rate, dataBytes: 0))
            else { throw CocoaError(.fileWriteUnknown) }
            handle = try FileHandle(forWritingTo: url)
            try handle.seekToEnd()
            self.rate = rate
        }

        func append(_ values: UnsafeBufferPointer<Float>) throws {
            guard !values.isEmpty else { return }
            var data = Data(count: values.count * 2)
            data.withUnsafeMutableBytes { raw in
                let out = raw.bindMemory(to: Int16.self)
                for (i, v) in values.enumerated() { out[i] = WatchWAV.quantize(v).littleEndian }
            }
            try handle.write(contentsOf: data)
            samples += values.count
            unsynced += values.count
            if unsynced >= rate * 5 { try sync() }
        }

        /// Writes the current sizes into the header.
        func sync() throws {
            unsynced = 0
            try handle.seek(toOffset: 0)
            try handle.write(contentsOf: WatchWAV.header(rate: rate, dataBytes: samples * 2))
            try handle.seekToEnd()
        }

        func close() throws {
            defer { try? handle.close() }
            try sync()
        }
    }

    static func quantize(_ v: Float) -> Int16 {
        guard v.isFinite else { return 0 }
        return Int16(max(-32_768, min(32_767, (v * 32_768).rounded())))
    }

    static func header(rate: Int, dataBytes: Int) -> Data {
        var d = Data()
        func text(_ s: String) { d.append(contentsOf: Array(s.utf8)) }
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(truncatingIfNeeded: v).littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: Int) { withUnsafeBytes(of: UInt16(truncatingIfNeeded: v).littleEndian) { d.append(contentsOf: $0) } }
        text("RIFF"); u32(36 + dataBytes); text("WAVE")
        text("fmt "); u32(16); u16(1); u16(1); u32(rate); u32(rate * 2); u16(2); u16(16)
        text("data"); u32(dataBytes)
        return d
    }

    struct Chunk { let id: String; let offset: UInt64; let size: UInt64 }

    /// RIFF chunks after "WAVE": id, where its data starts, its declared size (which may run past the end of a
    /// file that is still being written). Stops at the first chunk that does not fit or is not a chunk at all.
    static func chunks(_ handle: FileHandle, length: UInt64) throws -> [Chunk] {
        try handle.seek(toOffset: 0)
        guard let riff = try handle.read(upToCount: 12), riff.count == 12,
              riff.prefix(4) == Data("RIFF".utf8), riff.suffix(4) == Data("WAVE".utf8) else { return [] }
        var found: [Chunk] = []
        var at: UInt64 = 12
        while at + 8 <= length, found.count < 64 {
            try handle.seek(toOffset: at)
            guard let head = try handle.read(upToCount: 8), head.count == 8,
                  head.prefix(4).allSatisfy({ $0 >= 32 && $0 < 127 }),
                  let id = String(data: head.prefix(4), encoding: .ascii) else { break }
            let size = UInt64(head[head.startIndex + 4]) | UInt64(head[head.startIndex + 5]) << 8 |
                UInt64(head[head.startIndex + 6]) << 16 | UInt64(head[head.startIndex + 7]) << 24
            found.append(Chunk(id: id, offset: at + 8, size: size))
            guard at + 8 + size <= length else { break }
            at += 8 + size + (size & 1)
        }
        return found
    }

    /// Where the 16-bit mono PCM is. `samples` is what the header declares, never more than the file holds.
    struct Layout: Equatable {
        let rate: Int
        let dataOffset: UInt64
        let samples: Int
    }

    static func layout(_ handle: FileHandle) throws -> Layout? {
        let length = try handle.seekToEnd()
        let found = try chunks(handle, length: length)
        guard let fmt = found.first(where: { $0.id == "fmt " }), fmt.size >= 16,
              let data = found.first(where: { $0.id == "data" }) else { return nil }
        try handle.seek(toOffset: fmt.offset)
        guard let f = try handle.read(upToCount: 16), f.count == 16 else { return nil }
        func u16(_ i: Int) -> Int { Int(f[f.startIndex + i]) | Int(f[f.startIndex + i + 1]) << 8 }
        let rate = u16(4) | u16(6) << 16
        // PCM (or WAVE_FORMAT_EXTENSIBLE), mono, 16-bit.
        guard u16(0) == 1 || u16(0) == 0xFFFE, u16(2) == 1, u16(14) == 16, rate > 0 else { return nil }
        let available = (length - data.offset) / 2
        return Layout(rate: rate, dataOffset: data.offset, samples: Int(min(data.size / 2, available)))
    }

    /// Reads samples of a recording, also while `Writer` is still adding to it.
    final class Reader {
        private let handle: FileHandle
        let layout: Layout

        init(url: URL) throws {
            handle = try FileHandle(forReadingFrom: url)
            guard let layout = try WatchWAV.layout(handle) else { try? handle.close(); throw CocoaError(.fileReadCorruptFile) }
            self.layout = layout
        }

        deinit { try? handle.close() }

        /// Samples `[start, start + count)` as Float in [-1, 1); fewer if the file ends first.
        func samples(from start: Int, count: Int) throws -> [Float] {
            guard count > 0 else { return [] }
            try handle.seek(toOffset: layout.dataOffset + UInt64(start) * 2)
            guard let data = try handle.read(upToCount: count * 2) else { return [] }
            return data.withUnsafeBytes { raw in
                (0..<(data.count / 2)).map { i in
                    Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self))) / 32_768
                }
            }
        }
    }

    /// Cuts everything after the audio (an earlier transcript chunk) and sets the RIFF size. Returns the length.
    @discardableResult
    private static func truncateAfterAudio(_ handle: FileHandle) throws -> UInt64 {
        guard let layout = try layout(handle) else { throw CocoaError(.fileReadCorruptFile) }
        var end = layout.dataOffset + UInt64(layout.samples) * 2
        let length = try handle.seekToEnd()
        if end & 1 == 1 && end < length { end += 1 }      // keep the pad byte of an odd-sized chunk
        if length > end { try handle.truncate(atOffset: end) }
        try handle.seek(toOffset: 4)
        try handle.write(contentsOf: withUnsafeBytes(of: UInt32(truncatingIfNeeded: end - 8).littleEndian) { Data($0) })
        return end
    }

    /// Adds the version 2 transcript chunk after the audio, replacing one written before (a retry).
    static func appendTranscript(_ transcript: WatchPacket.Transcript, to url: URL) throws {
        let json = try JSONEncoder().encode(transcript)
        guard json.count <= maxTranscriptBytes else { throw CocoaError(.fileWriteOutOfSpace) }
        try repair(url)   // never cut off audio a stale header leaves out
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        let length = try truncateAfterAudio(handle)
        var chunk = Data(transcriptChunk.utf8)
        withUnsafeBytes(of: UInt32(json.count).littleEndian) { chunk.append(contentsOf: $0) }
        chunk.append(json)
        if json.count & 1 == 1 { chunk.append(0) }
        try handle.seekToEnd()
        try handle.write(contentsOf: chunk)
        try handle.seek(toOffset: 4)
        try handle.write(contentsOf: withUnsafeBytes(of: UInt32(truncatingIfNeeded: length + UInt64(chunk.count) - 8).littleEndian) { Data($0) })
    }

    /// The version 2 transcript, or nil when the file has none (or a malformed one).
    static func transcript(in url: URL) -> WatchPacket.Transcript? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let length = try? handle.seekToEnd(), let found = try? chunks(handle, length: length),
              let chunk = found.last(where: { $0.id == transcriptChunk }), chunk.size <= UInt64(maxTranscriptBytes),
              chunk.offset + chunk.size <= length, (try? handle.seek(toOffset: chunk.offset)) != nil,
              let data = try? handle.read(upToCount: Int(chunk.size)), data.count == Int(chunk.size) else { return nil }
        return try? JSONDecoder().decode(WatchPacket.Transcript.self, from: data)
    }

    /// iPhone keeps a plain WAV: drops the transcript chunk once it has been read.
    static func stripTranscript(_ url: URL) throws {
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        try truncateAfterAudio(handle)
    }

    /// A recording cut short may declare a few seconds less than it holds: for a file laid out as `Writer` writes it
    /// (data right after a 16-byte fmt chunk, nothing after the audio), set the sizes from the file's length.
    /// Leaves every other file alone. Returns the number of samples.
    @discardableResult
    static func repair(_ url: URL) throws -> Int {
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        let length = try handle.seekToEnd()
        let found = try chunks(handle, length: length)
        guard let layout = try layout(handle) else { throw CocoaError(.fileReadCorruptFile) }
        guard found.count >= 2, found[0].id == "fmt ", found[0].size == 16, found[1].id == "data",
              layout.dataOffset == UInt64(headerBytes), !found.contains(where: { $0.id == transcriptChunk }),
              length > UInt64(headerBytes) + UInt64(layout.samples) * 2 else { return layout.samples }
        let samples = Int((length - UInt64(headerBytes)) / 2)
        if length > UInt64(headerBytes + samples * 2) { try handle.truncate(atOffset: UInt64(headerBytes + samples * 2)) }
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header(rate: layout.rate, dataBytes: samples * 2))
        return samples
    }
}
