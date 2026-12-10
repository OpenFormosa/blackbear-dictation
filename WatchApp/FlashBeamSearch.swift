import Foundation

/// Token 3-gram LM over the Flash CTC vocabulary, memory-mapped from `FlashLM.bin`.
/// Layout and estimation: Tools/watch_lm.py. Pages load on demand and stay clean, so the
/// watch can drop them under memory pressure instead of terminating the app.
final class FlashTrigram {
    static let tokens = 8_192, bos = 8_192, eos = 8_193, vocab = 8_194
    private static let header = 64

    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let uniLogp: UnsafePointer<Float>
    private let uniBackoff: UnsafePointer<Float>
    private let biOffset: UnsafePointer<UInt32>
    private let triOffset: UnsafePointer<UInt32>
    private let biWord: UnsafePointer<UInt16>
    private let biLogp: UnsafePointer<Int16>
    private let biBackoff: UnsafePointer<Int16>
    private let triWord: UnsafePointer<UInt16>
    private let triLogp: UnsafePointer<Int16>
    private let scale: Double
    let bigrams: Int
    let trigrams: Int

    init(contentsOf url: URL) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw FlashError.invalidModel }
        defer { close(fd) }
        var info = stat()
        // Apple Watch runs arm64_32, where Int is 32 bits: validate sizes and header fields in Int64, and only
        // narrow to Int once the file length bounds them. (`Int(UInt32.max)` itself trapped there.)
        guard fstat(fd, &info) == 0, info.st_size >= Self.header, let length = Int(exactly: info.st_size) else {
            throw FlashError.invalidModel
        }
        guard let mapped = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), mapped != MAP_FAILED else {
            throw FlashError.invalidModel
        }
        func u32(_ i: Int) -> Int64 { Int64(UInt32(littleEndian: mapped.load(fromByteOffset: 4 + 4 * i, as: UInt32.self))) }
        let magic = Data(bytes: mapped, count: 4)
        let (v64, n2_64, n3_64) = (u32(2), u32(5), u32(6))
        let expected = Int64(Self.header) + 4 * (2 * v64 + (v64 + 1) + (n2_64 + 1)) + 2 * (3 * n2_64 + 2 * n3_64)
        guard magic == Data("BBLM".utf8), u32(0) == 1, u32(1) == 3, v64 == Int64(Self.vocab), u32(3) == Int64(Self.bos),
              u32(4) == Int64(Self.eos), u32(7) > 0, n2_64 < Int64(UInt32.max), n3_64 < Int64(UInt32.max),
              Int64(length) == expected else {
            munmap(mapped, length)
            throw FlashError.invalidModel
        }
        // The counts are below the file length, which is an Int: these cannot trap.
        let (v, n2, n3) = (Int(v64), Int(n2_64), Int(n3_64))
        var offset = Self.header
        func section<T>(_ count: Int, _ type: T.Type) -> UnsafePointer<T> {
            defer { offset += count * MemoryLayout<T>.stride }
            return UnsafePointer((mapped + offset).assumingMemoryBound(to: T.self))
        }
        base = mapped
        self.length = length
        uniLogp = section(v, Float.self)
        uniBackoff = section(v, Float.self)
        biOffset = section(v + 1, UInt32.self)
        triOffset = section(n2 + 1, UInt32.self)
        biWord = section(n2, UInt16.self)
        biLogp = section(n2, Int16.self)
        biBackoff = section(n2, Int16.self)
        triWord = section(n3, UInt16.self)
        triLogp = section(n3, Int16.self)
        scale = Double(u32(7))
        bigrams = n2
        trigrams = n3
        // Offsets index the word arrays: reject a file whose ranges could read past the mapping.
        guard Self.monotonic(biOffset, v + 1, end: n2), Self.monotonic(triOffset, n2 + 1, end: n3) else {
            munmap(mapped, length)
            throw FlashError.invalidModel
        }
    }

    deinit { munmap(base, length) }

    private static func monotonic(_ p: UnsafePointer<UInt32>, _ count: Int, end: Int) -> Bool {
        // Compare in Int64: a corrupted offset ≥ 2^31 must be rejected, not trap on a 32-bit watch. Monotonic and
        // ending at `end` bounds every offset, so later `Int(offset)` conversions are safe.
        guard p[0] == 0, Int64(p[count - 1]) == Int64(end) else { return false }
        for i in 1..<count where p[i] < p[i - 1] { return false }
        return true
    }

    private func find(_ words: UnsafePointer<UInt16>, _ start: Int, _ end: Int, _ w: Int) -> Int {
        var lo = start, hi = end
        while lo < hi {
            let mid = (lo + hi) >> 1
            if Int(words[mid]) < w { lo = mid + 1 } else { hi = mid }
        }
        return lo < end && Int(words[lo]) == w ? lo : -1
    }

    private func bigram(_ v: Int, _ w: Int) -> Int {
        find(biWord, Int(biOffset[v]), Int(biOffset[v + 1]), w)
    }

    /// ln p(w | u v). `u < 0` means the history is only `v` (sentence start).
    func score(_ u: Int, _ v: Int, _ w: Int) -> Double {
        var backoff = 0.0
        if u >= 0 {
            let uv = bigram(u, v)
            if uv >= 0 {
                let t = find(triWord, Int(triOffset[uv]), Int(triOffset[uv + 1]), w)
                if t >= 0 { return Double(triLogp[t]) / scale }
                backoff += Double(biBackoff[uv]) / scale
            }
        }
        let vw = bigram(v, w)
        if vw >= 0 { return backoff + Double(biLogp[vw]) / scale }
        return backoff + Double(uniBackoff[v]) + Double(uniLogp[w])
    }
}

/// Per-frame CTC scores from the watch model: the top-k tokens with ln-probabilities, and the blank ln-probability.
struct FlashFrames {
    let count: Int
    let k: Int
    let ids: [Int32]
    let logp: [Float]
    let blank: [Float]
}

/// CTC prefix beam search with token 3-gram shallow fusion:
/// score = ln P_ctc(prefix) + alpha * ln P_lm(prefix) + beta * tokens. Mirrors `beam_search` in Tools/watch_lm.py.
enum FlashBeamSearch {
    struct Settings: Equatable {
        var alpha = 0.4
        var beta = 1.0
        var beam = 10
        var tokenFloor = -12.0
        var blankSkip = log(0.999)
    }

    private static let negative = -1e30

    static func lae(_ a: Double, _ b: Double) -> Double {
        if a <= negative { return b }
        if b <= negative { return a }
        let m = a > b ? a : b
        return m + log1p(exp(-abs(a - b)))
    }

    /// Best token sequence, with the frame where each token was first proposed (for timestamps).
    static func decode(_ frames: FlashFrames, lm: FlashTrigram?, settings s: Settings) -> (tokens: [Int], frames: [Int]) {
        var stream = Stream(lm: lm, settings: s)
        stream.push(frames)
        return stream.best(final: true)
    }

    /// The same search, fed a few frames at a time while the watch records. Pushing a clip in any split gives exactly
    /// `decode` of the whole clip (Tests/WatchFlashChecks.swift). The prefix tree is compacted as it grows: a node no
    /// beam can reach again (neither an ancestor nor a descendant of a current beam) is dropped, and the survivors are
    /// renumbered in their original order, so ties still break as in the Python reference.
    struct Stream {
        private let lm: FlashTrigram?
        private let s: Settings
        private let fused: Bool
        private let compactAbove: Int
        /// The next compaction: the surviving tree keeps the whole best text, so on a long dictation the threshold
        /// grows with it and compaction stays occasional instead of running every step.
        private var compactAt: Int
        private var parent = [-1], token = [-1], lmScore = [0.0], born = [0]
        // Int64 keys: on a 32-bit watch `node << 14` would overflow Int once a long recording has 2^17 nodes.
        private var children: [Int64: Int] = [:]
        private var beams: [(node: Int, pb: Double, pnb: Double)] = [(0, 0, negative)]
        private var candidates: [(Int, Double)] = []
        /// Frames consumed so far; the next pushed frame has this index.
        private(set) var frame = 0
        var nodes: Int { token.count }

        init(lm: FlashTrigram?, settings: Settings, compactAbove: Int = 4_096) {
            self.lm = lm
            s = settings
            fused = lm != nil && settings.alpha != 0
            self.compactAbove = compactAbove
            compactAt = compactAbove
        }

        private func context(_ node: Int) -> (Int, Int) {
            if node == 0 { return (-1, FlashTrigram.bos) }
            let p = parent[node]
            return (p == 0 ? FlashTrigram.bos : token[p], token[node])
        }

        private mutating func child(_ node: Int, _ c: Int, at frame: Int) -> Int {
            let key = Int64(node) << 14 | Int64(c)
            if let existing = children[key] { return existing }
            var score = lmScore[node] + s.beta
            if fused, let lm {
                let (u, v) = context(node)
                score += s.alpha * lm.score(u, v, c)
            }
            parent.append(node); token.append(c); lmScore.append(score); born.append(frame)
            children[key] = token.count - 1
            return token.count - 1
        }

        mutating func push(_ frames: FlashFrames) {
            for i in 0..<frames.count {
                let t = frame
                frame += 1
                let b = Double(frames.blank[i])
                candidates.removeAll(keepingCapacity: true)
                if b < s.blankSkip {
                    var best = -Double.infinity
                    for j in 0..<frames.k { best = max(best, Double(frames.logp[i * frames.k + j])) }
                    for j in 0..<frames.k {
                        let id = Int(frames.ids[i * frames.k + j]), l = Double(frames.logp[i * frames.k + j])
                        if id > 0 && id < FlashTrigram.tokens && l >= best + s.tokenFloor { candidates.append((id, l)) }
                    }
                }
                var next: [Int: (pb: Double, pnb: Double)] = [:]
                for beam in beams {
                    let total = lae(beam.pb, beam.pnb)
                    var own = next[beam.node] ?? (negative, negative)
                    own.pb = lae(own.pb, total + b)
                    next[beam.node] = own
                    let last = beam.node == 0 ? -1 : token[beam.node]
                    for (c, l) in candidates {
                        if c == last {
                            var same = next[beam.node]!
                            same.pnb = lae(same.pnb, beam.pnb + l)
                            next[beam.node] = same
                            let n = child(beam.node, c, at: t)
                            var extended = next[n] ?? (negative, negative)
                            extended.pnb = lae(extended.pnb, beam.pb + l)
                            next[n] = extended
                        } else {
                            let n = child(beam.node, c, at: t)
                            var extended = next[n] ?? (negative, negative)
                            extended.pnb = lae(extended.pnb, total + l)
                            next[n] = extended
                        }
                    }
                }
                let ranked = next.map { (node: $0.key, pb: $0.value.pb, pnb: $0.value.pnb,
                                         score: lae($0.value.pb, $0.value.pnb) + lmScore[$0.key]) }
                    .sorted { $0.score != $1.score ? $0.score > $1.score : $0.node < $1.node }
                // Beams are visited in node order, as in the Python reference.
                beams = ranked.prefix(max(1, s.beam)).map { ($0.node, $0.pb, $0.pnb) }.sorted { $0.node < $1.node }
            }
            if token.count > compactAt {
                compact()
                compactAt = max(compactAbove, 2 * token.count)
            }
        }

        /// Drops nodes no beam can return to. Beams only stay or move to a child, so the future can touch only the
        /// current beams' descendants; their ancestors hold the text and LM context.
        private mutating func compact() {
            var keep = [Bool](repeating: false, count: token.count)
            keep[0] = true
            for beam in beams {
                var n = beam.node
                while n >= 0 && !keep[n] { keep[n] = true; n = parent[n] }
            }
            var live = [Bool](repeating: false, count: token.count)
            for beam in beams { live[beam.node] = true }
            // Children always have larger ids than their parent: one forward pass marks every descendant.
            for n in 1..<token.count where live[parent[n]] { live[n] = true }
            var map = [Int](repeating: -1, count: token.count)
            var newParent: [Int] = [], newToken: [Int] = [], newScore: [Double] = [], newBorn: [Int] = []
            for n in 0..<token.count where keep[n] || live[n] {
                map[n] = newToken.count
                newParent.append(n == 0 ? -1 : map[parent[n]])
                newToken.append(token[n]); newScore.append(lmScore[n]); newBorn.append(born[n])
            }
            children.removeAll(keepingCapacity: true)
            for n in 1..<newToken.count { children[Int64(newParent[n]) << 14 | Int64(newToken[n])] = n }
            parent = newParent; token = newToken; lmScore = newScore; born = newBorn
            beams = beams.map { (map[$0.node], $0.pb, $0.pnb) }
        }

        /// The best prefix so far. `final` adds the LM's end-of-sentence score, as at the end of a recording.
        func best(final: Bool) -> (tokens: [Int], frames: [Int]) {
            var best = -1, bestScore = -Double.infinity
            for beam in beams {
                var score = lae(beam.pb, beam.pnb) + lmScore[beam.node]
                if final, fused, let lm {
                    let (u, v) = context(beam.node)
                    score += s.alpha * lm.score(u, v, FlashTrigram.eos)
                }
                if score > bestScore { best = beam.node; bestScore = score }
            }
            var out: [Int] = [], at: [Int] = []
            while best > 0 { out.append(token[best]); at.append(born[best]); best = parent[best] }
            return (out.reversed(), at.reversed())
        }
    }
}
