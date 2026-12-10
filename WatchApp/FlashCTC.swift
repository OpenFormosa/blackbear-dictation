import Foundation

/// Collapse repeated frame IDs before removing blank. Decode the assembled UTF-8 bytes once:
/// byte-level BPE can split one Chinese character across several tokens.
enum FlashCTC {
    static func decode(_ frames: [Int], vocabulary: [Data]) throws -> String {
        try text(collapse(frames, vocabulary: vocabulary).tokens, vocabulary: vocabulary)
    }

    /// Greedy CTC: tokens and the frame where each was emitted.
    static func collapse(_ frames: [Int], vocabulary: [Data]) throws -> (tokens: [Int], frames: [Int]) {
        var previous = 0
        var tokens: [Int] = [], at: [Int] = []
        for (t, id) in frames.enumerated() {
            guard vocabulary.indices.contains(id) else { throw FlashError.invalidModel }
            if id != 0 && id != previous { tokens.append(id); at.append(t) }
            previous = id
        }
        return (tokens, at)
    }

    /// Already-collapsed token IDs (greedy or beam search) to text. `partial`: running text while recording, whose
    /// last character may still be missing bytes that the next tokens bring; hold those back instead of showing "�".
    static func text(_ tokens: [Int], vocabulary: [Data], partial: Bool = false) throws -> String {
        var bytes = Data()
        for id in tokens {
            guard id != 0, vocabulary.indices.contains(id) else { throw FlashError.invalidModel }
            bytes.append(vocabulary[id])
        }
        if partial {
            for _ in 0..<3 where !bytes.isEmpty && String(data: bytes, encoding: .utf8) == nil { bytes.removeLast() }
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The running text of a long dictation, for the watch screen: only its last `limit` tokens, after "…" when
    /// earlier text is left out (never starting inside a character that BPE split over several tokens).
    static func tail(_ tokens: [Int], vocabulary: [Data], limit: Int) throws -> String {
        guard tokens.count > limit else { return try text(tokens, vocabulary: vocabulary, partial: true) }
        var bytes = Data()
        for id in tokens.suffix(limit) {
            guard id != 0, vocabulary.indices.contains(id) else { throw FlashError.invalidModel }
            bytes.append(vocabulary[id])
        }
        while let first = bytes.first, first & 0xC0 == 0x80 { bytes.removeFirst() }
        for _ in 0..<3 where !bytes.isEmpty && String(data: bytes, encoding: .utf8) == nil { bytes.removeLast() }
        return "…" + String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// The streaming schedule of Tools/flash_stream.py (keep the two in step; Tests/flash_stream_geometry.json checks it).
/// Flash's encoder is chunk-causal, so the watch runs one fixed-shape step per 640 ms while recording. Step s emits
/// encoder frames 32s-1 ... 32s+30 (chunk s+1 of the original frame plan) from samples [15360s - 1440, 15360s + 15000),
/// once chunk s is complete; when recording stops, the remaining partial chunk runs as the last step.
enum FlashStreamPlan {
    static let rate = 24_000, win = 600, hop = 240
    static let chunk = 15_360, frames = 32, left = 128, keys = 160, conv = 30, mels = 67
    static let context = 1_440, window = 16_440, leftSamples = 61_440
    /// A last chunk with this many samples or more would emit a 33rd frame; its final ≤ 120 samples are dropped.
    static let tail = chunk - 120
    static let layers = 4, dim = 640
    static let masked: Float = -1e4

    static func usable(_ n: Int) -> Int {
        let r = n % chunk
        return r >= tail ? n - r + tail - 1 : n
    }

    static func melFrames(_ n: Int) -> Int { n <= 0 ? 0 : (n >= win ? (n - win) / hop + 1 : 0) + 1 }
    /// Encoder frames for n samples: the original model's output length.
    static func frameCount(_ n: Int) -> Int { (melFrames(n) + 1) / 2 }
    /// Steps of a finished recording of n usable samples: every complete chunk, then the tail.
    static func steps(_ n: Int) -> Int { n > 0 ? n / chunk + 1 : 0 }

    private static func ceilDiv(_ a: Int, _ b: Int) -> Int { a >= 0 ? (a + b - 1) / b : -((-a) / b) }

    struct Geometry: Equatable {
        var melValid: [Bool]        // [67]
        var frameValid: [Bool]      // [32]
        /// [keys * frames], key-major, as the model's (1, 160, 1, 32) inputs.
        var allowed: [Bool]
        /// Sample distance between key and query frame ends where allowed, else 0 (attn_delta = distance / 24000).
        var distance: [Int]
    }

    /// Inputs that place `step` in the original frame plan. total == nil: more audio follows; otherwise the recording
    /// ended with `total` usable samples and this is its last step.
    static func geometry(step: Int, total: Int?) -> Geometry {
        let limit = total.map(frameCount) ?? Int.max
        let melLimit = total.map(melFrames) ?? Int.max
        let melValid = (0..<mels).map { u -> Bool in let m = 64 * step - 6 + u; return m >= 0 && m < melLimit }
        func end(_ f: Int) -> Int { let e = 480 * f + win; return total.map { min(e, $0) } ?? e }
        func chunkOf(_ f: Int, _ e: Int) -> Int {
            guard let total else { return ceilDiv(e, chunk) }
            let regular = 480 * f + win <= total && e <= (total / chunk) * chunk
            return regular ? ceilDiv(e, chunk) : total / chunk + 1
        }
        let q = (0..<frames).map { 32 * step - 1 + $0 }, k = (0..<keys).map { 32 * step - 1 - left + $0 }
        let qv = q.map { $0 >= 0 && $0 < limit }, kv = k.map { $0 >= 0 && $0 < limit }
        let eq = q.map(end), ek = k.map(end)
        let cq = zip(q, eq).map(chunkOf), ck = zip(k, ek).map(chunkOf)
        var allowed = [Bool](repeating: false, count: keys * frames), distance = [Int](repeating: 0, count: keys * frames)
        for a in 0..<keys {
            for b in 0..<frames {
                // A frame that is not emitted attends to every real key: never an all-masked row.
                let ok = qv[b] ? (kv[a] && ck[a] <= cq[b] && ek[a] >= eq[b] - leftSamples) : kv[a]
                allowed[a * frames + b] = ok
                distance[a * frames + b] = ok ? abs(eq[b] - ek[a]) : 0
            }
        }
        return Geometry(melValid: melValid, frameValid: qv, allowed: allowed, distance: distance)
    }
}

enum FlashError: LocalizedError {
    case missingModel, invalidModel, recording, permission, emptyAudio

    var errorDescription: String? {
        switch self {
        case .missingModel: "找不到黑熊 Flash 模型。請安裝含模型的版本。"
        case .invalidModel: "黑熊 Flash 模型、語言模型或詞表無法讀取，或不是串流版模型。"
        case .recording: "無法錄音。請確認 Apple Watch 的麥克風可用。"
        case .permission: "尚未開放麥克風。請在 Apple Watch 的設定中允許黑熊聽寫。"
        case .emptyAudio: "錄音太短，請再試一次。"
        }
    }
}
