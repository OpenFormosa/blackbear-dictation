import Foundation

enum NativeBlackBearError: LocalizedError {
    case incompatible(String), packMissing, unsupportedAudio, zeroCues
    var errorDescription: String? {
        switch self {
        case .incompatible(let issue): return "BlackBear 模型包不相容：\(issue)"
        case .packMissing: return "請先在引擎設定匯入 BlackBear 本機模型資料夾。"
        case .unsupportedAudio: return "這段錄音無法轉成模型所需的單軌音訊。"
        case .zeroCues: return "指定片段沒有內容；已保留原稿。"
        }
    }
}

/// GPT-2 byte-level BPE layout used by the pinned Pangolin tokenizer.
final class PangolinBPE {
    private struct Document: Decodable {
        let model: Model
        let added_tokens: [Added]
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int32]
            let merges: [[String]]
        }
        struct Added: Decodable { let id: Int32; let content: String; let special: Bool }
    }
    private let vocab: [String: Int32]
    private let tokens: [Int32: String]
    private let ranks: [String: Int]
    private let added: [String: Int32]
    private let specials: Set<Int32>
    private let splitter: NSRegularExpression
    private let addedSplitter: NSRegularExpression
    private let byteToChar: [String]
    private let charToByte: [Unicode.Scalar: UInt8]
    private var cache: [String: [Int32]] = [:]

    init(url: URL) throws {
        let d = try JSONDecoder().decode(Document.self, from: Data(contentsOf: url))
        guard d.model.type == "BPE", d.model.merges.allSatisfy({ $0.count == 2 })
        else { throw NativeBlackBearError.incompatible("tokenizer") }
        vocab = d.model.vocab
        var reverse: [Int32: String] = [:]
        for (key, id) in d.model.vocab { reverse[id] = key }
        for token in d.added_tokens { reverse[token.id] = token.content }
        tokens = reverse
        let pairs = d.model.merges.enumerated().map { ($0.element.joined(separator: "\u{0}"), $0.offset) }
        ranks = Dictionary(pairs, uniquingKeysWith: min)
        added = Dictionary(d.added_tokens.map { ($0.content, $0.id) }, uniquingKeysWith: { old, _ in old })
        specials = Set(d.added_tokens.filter(\.special).map(\.id))
        let literal = d.added_tokens.map(\.content).filter { !$0.isEmpty }
            .sorted { $0.count > $1.count }.map { NSRegularExpression.escapedPattern(for: $0) }
        try addedSplitter = NSRegularExpression(pattern: literal.isEmpty ? "(?!)" : literal.joined(separator: "|"))
        try splitter = NSRegularExpression(pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
        let direct = Set(Array(33...126) + Array(161...172) + Array(174...255))
        var next = 256, forward = [String](), backward = [Unicode.Scalar: UInt8]()
        for byte in 0...255 {
            let scalar = Unicode.Scalar(direct.contains(byte) ? byte : next)!
            if !direct.contains(byte) { next += 1 }
            forward.append(String(scalar))
            backward[scalar] = UInt8(byte)
        }
        byteToChar = forward
        charToByte = backward
    }

    func encode(_ text: String) throws -> [Int32] {
        let source = text as NSString
        let matched = addedSplitter.matches(in: text, range: NSRange(location: 0, length: source.length))
        var out = [Int32](), pos = 0
        for m in matched {
            if m.range.location > pos {
                try out.append(contentsOf: plain(source.substring(with: NSRange(location: pos, length: m.range.location - pos))))
            }
            let token = source.substring(with: m.range)
            if let id = added[token] { out.append(id) }
            pos = NSMaxRange(m.range)
        }
        if pos < source.length { try out.append(contentsOf: plain(source.substring(from: pos))) }
        return out
    }

    private func plain(_ text: String) throws -> [Int32] {
        let source = text as NSString
        var out = [Int32]()
        for match in splitter.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            let piece = source.substring(with: match.range)
            if let saved = cache[piece] { out += saved; continue }
            var units = piece.utf8.map { byteToChar[Int($0)] }
            while units.count > 1 {
                var best = Int.max, chosen: (String, String)?
                for i in 0..<(units.count - 1) {
                    let key = units[i] + "\u{0}" + units[i+1]
                    if let rank = ranks[key], rank < best {
                        best = rank; chosen = (units[i], units[i+1])
                    }
                }
                guard let (a, b) = chosen else { break }
                var merged = [String](), i = 0
                while i < units.count {
                    if i + 1 < units.count, units[i] == a, units[i+1] == b {
                        merged.append(a+b); i += 2
                    } else { merged.append(units[i]); i += 1 }
                }
                units = merged
            }
            let ids = try units.map {
                guard let id = vocab[$0] else { throw NativeBlackBearError.incompatible("missing byte token") }
                return id
            }
            if cache.count >= 4096 { cache.removeAll(keepingCapacity: true) }
            cache[piece] = ids
            out += ids
        }
        return out
    }

    func decode(_ ids: [Int32]) -> String {
        var bytes = [UInt8]()
        for id in ids where !specials.contains(id) {
            guard let piece = tokens[id] else { continue }
            for scalar in piece.unicodeScalars {
                if let byte = charToByte[scalar] { bytes.append(byte) }
                else { bytes.append(contentsOf: String(scalar).utf8) }
            }
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
