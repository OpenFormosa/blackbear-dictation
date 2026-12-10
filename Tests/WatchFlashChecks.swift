import Foundation

/// Logic checks for the watch decoder. Compile with WatchApp/FlashCTC.swift and WatchApp/FlashBeamSearch.swift.
/// Optional: BLACKBEAR_WATCH_LM=<FlashLM.bin> BLACKBEAR_WATCH_PARITY=<parity.json from Tools/tune_watch_lm.py>
/// compares the Swift beam search and LM lookups with the Python reference on real model scores.
@main
struct WatchFlashChecks {
    struct Parity: Decodable {
        struct Settings: Decodable { let alpha: Double; let beta: Double; let beam: Int }
        struct Case: Decodable {
            let id: String; let frames: Int; let k: Int
            let ids: [Int32]; let logp: [Float]; let blank: [Float]
            let plain: [Int]; let fused: [Int]
        }
        let settings: Settings
        let cases: [Case]
        let scores: [[Double]]
    }

    static func main() throws {
        setvbuf(stdout, nil, _IONBF, 0)
        let vocab = [Data(), Data([0xe5]), Data([0x85, 0xac]), Data("館".utf8)]
        let result = try FlashCTC.decode([0, 1, 1, 2, 2, 3, 0, 3], vocabulary: vocab)
        precondition(result == "公館館")
        let silence = try FlashCTC.decode([0, 0, 0], vocabulary: vocab)
        precondition(silence.isEmpty)
        do {
            _ = try FlashCTC.decode([0, 4], vocabulary: vocab)
            fatalError("Expected invalid model")
        } catch FlashError.invalidModel { }
        let joined = try FlashCTC.text([1, 2, 3], vocabulary: vocab)
        precondition(joined == "公館")
        print("CTC collapse, split UTF-8, silence and out-of-range ID passed.")

        // Without an LM and with beam 1, prefix beam search must equal greedy CTC.
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<20 {
            let frames = Int.random(in: 1...120, using: &rng), k = 4
            var ids: [Int32] = [], logp: [Float] = [], blank: [Float] = [], greedy: [Int] = []
            for _ in 0..<frames {
                // One label dominates each frame (p > 0.9): then the best prefix is the greedy path.
                var raw = (0..<12).map { _ in Double.random(in: -1...1, using: &rng) }
                raw[Int.random(in: 0..<12, using: &rng)] += 6
                let norm = log(raw.map(exp).reduce(0, +))
                let lp = raw.map { $0 - norm }
                let order = lp.indices.sorted { lp[$0] > lp[$1] }.prefix(k)
                ids += order.map { Int32($0) }
                logp += order.map { Float(lp[$0]) }
                blank.append(Float(lp[0]))
                greedy.append(order.first!)
            }
            let frameData = FlashFrames(count: frames, k: k, ids: ids, logp: logp, blank: blank)
            var s = FlashBeamSearch.Settings(); s.beam = 1; s.blankSkip = 0; s.alpha = 0; s.beta = 0
            var collapsed: [Int] = [], last = 0
            for g in greedy { if g != 0 && g != last { collapsed.append(g) }; last = g }
            precondition(FlashBeamSearch.decode(frameData, lm: nil, settings: s).tokens == collapsed, "beam 1 differs from greedy")
        }
        print("Beam search without LM matches greedy CTC.")

        try streamChecks()

        // A truncated or foreign file must be rejected, never read out of bounds.
        let junk = FileManager.default.temporaryDirectory.appendingPathComponent("bad-\(UUID()).bin")
        try Data("BBLM".utf8 + [UInt8](repeating: 7, count: 200)).write(to: junk)
        defer { try? FileManager.default.removeItem(at: junk) }
        do { _ = try FlashTrigram(contentsOf: junk); fatalError("accepted a corrupt LM") } catch FlashError.invalidModel { }
        print("Corrupt LM rejected.")

        try packetChecks()
        try longChecks()
        try fuzzChecks()

        let env = ProcessInfo.processInfo.environment
        guard let lmPath = env["BLACKBEAR_WATCH_LM"], let parityPath = env["BLACKBEAR_WATCH_PARITY"] else {
            print("Skipped LM parity: set BLACKBEAR_WATCH_LM and BLACKBEAR_WATCH_PARITY.")
            return
        }
        let lm = try FlashTrigram(contentsOf: URL(fileURLWithPath: lmPath))
        let parity = try JSONDecoder().decode(Parity.self, from: Data(contentsOf: URL(fileURLWithPath: parityPath)))
        for probe in parity.scores {
            let got = lm.score(Int(probe[0]), Int(probe[1]), Int(probe[2]))
            precondition(abs(got - probe[3]) < 1e-9, "LM score differs for \(probe): \(got)")
        }
        var settings = FlashBeamSearch.Settings()
        settings.alpha = parity.settings.alpha; settings.beta = parity.settings.beta; settings.beam = parity.settings.beam
        var plainSettings = settings; plainSettings.alpha = 0; plainSettings.beta = 0
        for c in parity.cases {
            let frames = FlashFrames(count: c.frames, k: c.k, ids: c.ids, logp: c.logp, blank: c.blank)
            let plain = FlashBeamSearch.decode(frames, lm: nil, settings: plainSettings).tokens
            let fused = FlashBeamSearch.decode(frames, lm: lm, settings: settings).tokens
            precondition(plain == c.plain, "\(c.id): plain beam differs\n swift \(plain)\n python \(c.plain)")
            precondition(fused == c.fused, "\(c.id): LM beam differs\n swift \(fused)\n python \(c.fused)")
            // As on the watch: 32 frames per 640 ms step, compacting the tree as it goes.
            var stream = FlashBeamSearch.Stream(lm: lm, settings: settings, compactAbove: 64)
            for start in stride(from: 0, to: c.frames, by: 32) {
                let n = min(32, c.frames - start)
                stream.push(FlashFrames(count: n, k: c.k, ids: Array(c.ids[start * c.k..<(start + n) * c.k]),
                                        logp: Array(c.logp[start * c.k..<(start + n) * c.k]),
                                        blank: Array(c.blank[start..<start + n])))
            }
            precondition(stream.best(final: true).tokens == c.fused, "\(c.id): streamed LM beam differs from Python")
        }
        print("Swift matches the Python reference on \(parity.cases.count) clips and \(parity.scores.count) LM lookups.")

        // Worst case for the watch: a full 10.24 s window, every frame contested.
        let k = parity.cases.first?.k ?? 8
        var ids: [Int32] = [], logp: [Float] = [], blank: [Float] = []
        for t in 0..<512 {
            for j in 0..<k { ids.append(Int32(1 + (t * 7 + j * 131) % 8000)); logp.append(-0.7 - Float(j) * 0.4) }
            blank.append(-1.2)
        }
        let worst = FlashFrames(count: 512, k: k, ids: ids, logp: logp, blank: blank)
        let started = Date()
        _ = FlashBeamSearch.decode(worst, lm: lm, settings: settings)
        print(String(format: "Worst-case 512-frame LM beam search on this Mac: %.1f ms", Date().timeIntervalSince(started) * 1000))
    }

    struct GeometryFixture: Decodable {
        struct Case: Decodable {
            let step: Int; let total: Int?
            let melValid: String; let frameValid: String
            let allowedCount: Int; let allowedWeighted: Int; let distanceWeighted: Int
        }
        let cases: [Case]
    }

    /// Streaming: the Swift schedule equals Tools/flash_stream.py (which Tests/test_flash_stream.py checks against the
    /// original model's frame plan), and the beam search gives the same result however the frames are split.
    static func streamChecks() throws {
        let path = ProcessInfo.processInfo.environment["BLACKBEAR_STREAM_FIXTURE"] ?? "Tests/flash_stream_geometry.json"
        let fixture = try JSONDecoder().decode(GeometryFixture.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        for c in fixture.cases {
            let g = FlashStreamPlan.geometry(step: c.step, total: c.total)
            let bits = { (v: [Bool]) in v.map { $0 ? "1" : "0" }.joined() }
            precondition(bits(g.melValid) == c.melValid && bits(g.frameValid) == c.frameValid,
                         "step \(c.step) total \(String(describing: c.total)): validity differs")
            var count = 0, weighted = 0, distance = 0
            for i in 0..<g.allowed.count {
                if g.allowed[i] { count += 1; weighted += i + 1 }
                distance += (i + 1) * g.distance[i]
            }
            precondition(count == c.allowedCount && weighted == c.allowedWeighted && distance == c.distanceWeighted,
                         "step \(c.step) total \(String(describing: c.total)): attention geometry differs from Python")
        }
        for n in [0, 1, 2_400, 15_239, 15_240, 15_359, 15_360, 30_720, 245_760, 300_000] {
            let u = FlashStreamPlan.usable(n)
            precondition(n - u <= 120 && (u == 0 || FlashStreamPlan.frameCount(u) - 1 <= 32 * (FlashStreamPlan.steps(u) - 1) + 30))
        }
        print("Stream geometry matches Python on \(fixture.cases.count) steps.")

        var rng = SplitMix(state: 99)
        var compacted = 0
        for round in 0..<60 {
            let frames = Int.random(in: 1...400, using: &rng), k = 8
            var ids: [Int32] = [], logp: [Float] = [], blank: [Float] = []
            for _ in 0..<frames {
                // Contested frames over a small vocabulary, so prefixes merge, split and get re-proposed.
                let b = Float.random(in: -4 ... -0.01, using: &rng)
                blank.append(b)
                var used = Set<Int32>()
                for j in 0..<k {
                    var id = Int32.random(in: 1...40, using: &rng)
                    while used.contains(id) { id = Int32.random(in: 1...40, using: &rng) }
                    used.insert(id)
                    ids.append(id); logp.append(-0.3 - Float(j) * Float.random(in: 0.1...1.5, using: &rng))
                }
            }
            var settings = FlashBeamSearch.Settings()
            settings.beam = Int.random(in: 1...12, using: &rng); settings.alpha = 0; settings.beta = Double.random(in: -1...2, using: &rng)
            let whole = FlashBeamSearch.decode(FlashFrames(count: frames, k: k, ids: ids, logp: logp, blank: blank),
                                               lm: nil, settings: settings)
            var stream = FlashBeamSearch.Stream(lm: nil, settings: settings, compactAbove: round % 2 == 0 ? 8 : 4_096)
            var full = FlashBeamSearch.Stream(lm: nil, settings: settings, compactAbove: Int.max)
            var start = 0
            while start < frames {
                let n = min(frames - start, Int.random(in: 1...40, using: &rng))
                let part = FlashFrames(count: n, k: k, ids: Array(ids[start * k..<(start + n) * k]),
                                       logp: Array(logp[start * k..<(start + n) * k]), blank: Array(blank[start..<start + n]))
                stream.push(part); full.push(part)
                start += n
                precondition(stream.best(final: false) == full.best(final: false), "round \(round): running text differs")
            }
            let streamed = stream.best(final: true)
            precondition(streamed.tokens == whole.tokens && streamed.frames == whole.frames,
                         "round \(round): streamed beam search differs\n \(streamed)\n \(whole)")
            precondition(stream.nodes <= full.nodes)
            compacted += full.nodes - stream.nodes
        }
        precondition(compacted > 0, "compaction never dropped a node")
        print("Streamed beam search (any split, compaction dropped \(compacted) nodes) equals decoding the whole clip.")
    }

    struct SplitMix: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    /// Seeded fuzzing of everything that takes outside input: phone-side packet validation, watch-side segmentation
    /// (its output must always pass that validation and keep every character), beam search on arbitrary scores,
    /// and the LM reader on corrupted files. BLACKBEAR_FUZZ_SEED / BLACKBEAR_FUZZ_ROUNDS reproduce or extend a run.
    static func fuzzChecks() throws {
        let env = ProcessInfo.processInfo.environment
        let seed = UInt64(env["BLACKBEAR_FUZZ_SEED"] ?? "") ?? 20_261_206
        let rounds = Int(env["BLACKBEAR_FUZZ_ROUNDS"] ?? "") ?? 1
        var rng = SplitMix(state: seed)

        // 1. Garbled metadata: never crash; anything accepted satisfies every invariant the phone relies on.
        let good = WatchPacket(duration: 4, text: "今天天氣很好", greedyText: "今天天氣很好", decoder: "ctc+3gram",
                               segments: [.init(start: 0, end: 2, text: "今天"), .init(start: 2.5, end: 4, text: "天氣很好")],
                               audioSHA256: String(repeating: "0f", count: 32)).metadata
        func randomValue() -> Any {
            switch Int.random(in: 0..<11, using: &rng) {
            case 0: return Double.nan
            case 1: return [Double.infinity, -Double.infinity, -0.0, 1e300].randomElement(using: &rng)!
            case 2: return Double.random(in: -20...20, using: &rng)
            case 3: return Int.random(in: -5...100, using: &rng)
            case 4: return String(repeating: "字", count: Int.random(in: 0...2_100, using: &rng))
            case 5: return (0..<Int.random(in: 0...140, using: &rng)).map { _ in Double.random(in: -1...12, using: &rng) as NSNumber }
            case 6: return (0..<Int.random(in: 0...70, using: &rng)).map { _ in "段" }
            case 7: return Data((0..<Int.random(in: 0...64, using: &rng)).map { _ in UInt8.random(in: 0...255, using: &rng) })
            case 8: return ["ctc", "ctc+3gram", "blackbear.watch/1", UUID().uuidString, String(repeating: "a", count: 64),
                            String(repeating: "A", count: 64), ""].randomElement(using: &rng)!
            case 9: return [1, "x", 2.5] as [Any]
            default: return Date()
            }
        }
        var accepted = 0
        for _ in 0..<(4_000 * rounds) {
            var m = good
            for _ in 0..<Int.random(in: 1...4, using: &rng) {
                let key = good.keys.randomElement(using: &rng)!
                if Bool.random(using: &rng) { m[key] = nil } else { m[key] = randomValue() }
            }
            guard let p = WatchPacket(metadata: m) else { continue }
            accepted += 1
            precondition(p.duration > 0 && p.duration <= WatchPacket.maxDuration && p.segments.count <= 64)
            precondition(p.text.count <= WatchPacket.maxText && p.audioSHA256.count == 64)
            var end = 0.0
            for s in p.segments {
                precondition(s.start >= end - 1e-6 && s.start < s.end && s.end <= p.duration + 1e-6 && s.end - s.start <= 6.4 + 1e-6)
                end = s.end
            }
            precondition(WatchPacket(metadata: p.metadata) == p)
        }
        print("Fuzzed \(4_000 * rounds) garbled packets: \(accepted) accepted, all valid.")

        // 2. Watch segmentation on random byte-level tokenisations of real text, at every clip length.
        let pieces = ["今天", "天氣", "很好", "鹿港", "老街", "OpenFormosa", " OK", "滷肉飯", "請在週五前", "😀", "臺北", "。"]
        for _ in 0..<(3_000 * rounds) {
            let samples = Int.random(in: 2_400...245_760, using: &rng)
            let frameCount = (samples >= 600 ? (samples - 600) / 240 + 1 + 2 : 2) / 2
            let duration = Double(samples) / 24_000
            var text = ""
            for _ in 0..<Int.random(in: 0...60, using: &rng) { text += pieces.randomElement(using: &rng)! }
            // Cut the UTF-8 bytes anywhere, as byte-level BPE may (a character can span several tokens), and now and
            // then drop a byte, as a model can emit a broken character.
            var bytes = Array(text.utf8)
            if !bytes.isEmpty && Int.random(in: 0..<4, using: &rng) == 0 { bytes.remove(at: Int.random(in: 0..<bytes.count, using: &rng)) }
            text = String(decoding: bytes, as: UTF8.self)
            var vocab: [Data] = [Data()], i = 0
            while i < bytes.count {
                let n = min(bytes.count - i, Int.random(in: 1...6, using: &rng))
                vocab.append(Data(bytes[i..<(i + n)]))
                i += n
            }
            let tokens = Array(1..<vocab.count)
            guard tokens.count <= frameCount else { continue }
            // Emission frames: increasing, with occasional long pauses.
            var frames: [Int] = [], f = 0
            for t in 0..<tokens.count {
                let room = frameCount - 1 - f - (tokens.count - 1 - t)
                f += t == 0 ? Int.random(in: 0...max(0, min(room, 40)), using: &rng)
                    : 1 + Int.random(in: 0...max(0, min(room, Bool.random(using: &rng) ? 2 : 60)), using: &rng)
                frames.append(min(f, frameCount - 1))
            }
            let segments = WatchPacket.segments(tokens: tokens, frames: frames, bytes: { vocab[$0] }, duration: duration)
            let packet = WatchPacket(duration: duration, text: text, greedyText: text, decoder: "ctc+3gram",
                                     segments: segments, audioSHA256: String(repeating: "0", count: 64))
            precondition(WatchPacket(metadata: packet.metadata) != nil,
                         "phone would refuse watch segments: \(segments.map { ($0.start, $0.end, $0.text) }) duration \(duration)")
            let squash = { (s: String) in s.filter { !$0.isWhitespace } }
            precondition(squash(segments.map(\.text).joined()) == squash(text),
                         "segmentation lost text: \(segments.map(\.text)) vs \(text) frames \(frames) duration \(duration)")
        }
        print("Fuzzed \(3_000 * rounds) watch segmentations: all accepted by the phone, no text lost.")

        // 3. Beam search on arbitrary scores, including blank, out-of-range ids and non-finite values.
        let lm = env["BLACKBEAR_WATCH_LM"].flatMap { try? FlashTrigram(contentsOf: URL(fileURLWithPath: $0)) }
        for round in 0..<(300 * rounds) {
            let count = Int.random(in: 0...512, using: &rng), k = Int.random(in: 1...8, using: &rng)
            func score() -> Float {
                switch Int.random(in: 0..<40, using: &rng) {
                case 0: return .nan
                case 1: return -.infinity
                case 2: return 0
                default: return Float.random(in: -14...0, using: &rng)
                }
            }
            let ids = (0..<(count * k)).map { _ in Int32.random(in: -3...9_000, using: &rng) }
            let frames = FlashFrames(count: count, k: k, ids: ids, logp: (0..<(count * k)).map { _ in score() },
                                     blank: (0..<count).map { _ in score() })
            var s = FlashBeamSearch.Settings()
            s.beam = Int.random(in: 1...16, using: &rng)
            s.alpha = round % 2 == 0 ? 0 : Double.random(in: 0...2, using: &rng)
            s.beta = Double.random(in: -2...8, using: &rng)
            let a = FlashBeamSearch.decode(frames, lm: lm, settings: s)
            let b = FlashBeamSearch.decode(frames, lm: lm, settings: s)
            precondition(a.tokens == b.tokens && a.frames == b.frames, "beam search is not deterministic")
            precondition(a.tokens.count == a.frames.count && a.tokens.allSatisfy { (1..<FlashTrigram.tokens).contains($0) })
            precondition(zip(a.frames, a.frames.dropFirst()).allSatisfy { $0 <= $1 } && a.frames.allSatisfy { (0..<max(1, count)).contains($0) })
        }
        print("Fuzzed \(300 * rounds) beam searches\(lm == nil ? " (no LM; set BLACKBEAR_WATCH_LM to include it)" : " with the LM"): deterministic, ids and times in range.")

        // 4. The LM reader on damaged copies of the real file: reject or read safely, never fault.
        guard let lmPath = env["BLACKBEAR_WATCH_LM"], let original = try? Data(contentsOf: URL(fileURLWithPath: lmPath)) else {
            print("Skipped LM file fuzzing: set BLACKBEAR_WATCH_LM.")
            return
        }
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("fuzz-\(UUID()).bin")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let offsetsEnd = 64 + 4 * (2 * FlashTrigram.vocab + FlashTrigram.vocab + 1)
        var loaded = 0
        for _ in 0..<(200 * rounds) {
            var bytes = [UInt8](original)
            switch Int.random(in: 0..<4, using: &rng) {
            case 0: bytes.removeLast(Int.random(in: 1...min(4_096, bytes.count - 1), using: &rng))
            case 1: bytes += (0..<Int.random(in: 1...64, using: &rng)).map { _ in UInt8.random(in: 0...255, using: &rng) }
            default:
                // Mostly the header and offset tables, where damage is dangerous.
                for _ in 0..<Int.random(in: 1...8, using: &rng) {
                    let at = Bool.random(using: &rng) ? Int.random(in: 0..<min(bytes.count, offsetsEnd + 64 * 1024), using: &rng)
                        : Int.random(in: 0..<bytes.count, using: &rng)
                    bytes[at] ^= UInt8.random(in: 1...255, using: &rng)
                }
            }
            try Data(bytes).write(to: scratch)
            guard let damaged = try? FlashTrigram(contentsOf: scratch) else { continue }
            loaded += 1
            for _ in 0..<2_000 {
                _ = damaged.score(Int.random(in: -1..<FlashTrigram.bos + 1, using: &rng),
                                  Int.random(in: 1...FlashTrigram.bos, using: &rng),
                                  Int.random(in: 1...FlashTrigram.eos, using: &rng))
            }
        }
        print("Fuzzed \(200 * rounds) damaged LM files: \(200 * rounds - loaded) rejected, \(loaded) read safely.")
    }

    /// Watch → iPhone metadata: round trip, validation, and pause/length/UTF-8-aware segmentation.
    static func packetChecks() throws {
        let words: [Int: Data] = [1: Data("今天".utf8), 2: Data("天氣".utf8), 3: Data([0xe5]), 4: Data([0x85, 0xac]),
                                  5: Data("館".utf8), 6: Data("很好".utf8)]
        // Tokens at 0.2 s, 0.4 s | pause | 2.0 s (split character), 2.04 s, 2.3 s
        let segments = WatchPacket.segments(tokens: [1, 2, 3, 4, 5, 6], frames: [10, 20, 100, 102, 115, 116],
                                            bytes: { words[$0]! }, duration: 3.0)
        precondition(segments.map(\.text) == ["今天天氣", "公館很好"], "\(segments)")
        precondition(segments[0].start == 0 && segments[0].end <= segments[1].start && segments[1].end <= 3.0)
        // A long run without pauses is cut before 6.4 s, never inside a character.
        let long = WatchPacket.segments(tokens: Array(repeating: 6, count: 100), frames: Array(stride(from: 0, to: 500, by: 5)),
                                        bytes: { words[$0]! }, duration: 10.24)
        precondition(long.count >= 2 && long.allSatisfy { $0.end - $0.start <= 6.4 + 1e-9 }, "\(long.map { ($0.start, $0.end) })")
        let split = WatchPacket.segments(tokens: [3, 4], frames: [10, 80], bytes: { words[$0]! }, duration: 2)
        precondition(split.map(\.text) == ["公"], "split character must stay whole: \(split)")
        // A malformed character (a lead byte with nothing after it) must not stop later cuts.
        let broken = WatchPacket.segments(tokens: [3, 1, 2, 6, 1], frames: [10, 12, 20, 100, 200],
                                          bytes: { words[$0]! }, duration: 5)
        precondition(broken.count == 3 && broken[1].text == "很好" && broken[2].text == "今天", "\(broken)")

        let packet = WatchPacket(duration: 3.0, text: "今天天氣公館很好", greedyText: "今天天氣公館很好", decoder: "ctc+3gram",
                                 segments: segments, audioSHA256: String(repeating: "a", count: 64))
        precondition(WatchPacket(metadata: packet.metadata) == packet, "metadata round trip")
        let plist = try PropertyListSerialization.data(fromPropertyList: packet.metadata, format: .binary, options: 0)
        let decoded = try PropertyListSerialization.propertyList(from: plist, format: nil) as! [String: Any]
        precondition(WatchPacket(metadata: decoded) == packet, "plist round trip")
        for (key, value) in [("kind", "other" as Any), ("duration", 99.0 as Any), ("decoder", "lm" as Any),
                             ("audioSHA256", "ABC" as Any), ("segmentTimes", [2.0, 1.0] as Any), ("id", "x" as Any)] {
            var bad = packet.metadata
            bad[key] = value
            precondition(WatchPacket(metadata: bad) == nil, "accepted bad \(key)")
        }
        precondition(WatchPacket.ackID(WatchPacket.ack(packet.id)) == packet.id)
        precondition(WatchPacket.ackID(["kind": "x", "id": packet.id.uuidString]) == nil)
        print("Watch packet round trip, validation and segmentation passed.")
    }

    /// `precondition` for checks that call throwing code.
    static func check(_ condition: @autoclosure () throws -> Bool, _ message: @autoclosure () -> String = "",
                      line: UInt = #line) throws {
        if try !condition() { fatalError("check failed: " + message(), line: line) }
    }

    /// Long dictation: the recording file (written while read back, crash repair, transcript chunk), version 2
    /// packets, and the live caption tail.
    static func longChecks() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("watch-long-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        var rng = SplitMix(state: 11)
        let values = (0..<200_000).map { _ in Float(Int(rng.next() % 2_001) - 1_000) / 900 }   // some past ±1
        let expected = values.map { Float(WatchWAV.quantize($0)) / 32_768 }

        // Written in pieces and read back while the header still says 0 samples, then closed.
        let url = dir.appendingPathComponent("a.wav")
        let writer = try WatchWAV.Writer(url: url, rate: 24_000)
        let live = try WatchWAV.Reader(url: url)
        var read: [Float] = []
        for start in stride(from: 0, to: values.count, by: 7_777) {
            let piece = Array(values[start..<min(values.count, start + 7_777)])
            try piece.withUnsafeBufferPointer { try writer.append($0) }
            read += try live.samples(from: read.count, count: writer.samples - read.count)
        }
        precondition(read == expected, "live read back")
        try writer.close()
        let closed = try WatchWAV.Reader(url: url)
        precondition(closed.layout == WatchWAV.Layout(rate: 24_000, dataOffset: 44, samples: values.count))
        try check(closed.samples(from: 123_456, count: 10) == Array(expected[123_456..<123_466]))
        try check(WatchWAV.repair(url) == values.count, "a closed file needs no repair")

        // Cut short: the header still has the size of the last sync (after the first append), not the last 1 001.
        let cut = dir.appendingPathComponent("cut.wav")
        do {
            let w = try WatchWAV.Writer(url: cut, rate: 24_000)
            try values.withUnsafeBufferPointer { try w.append($0) }       // past 5 s: syncs the header
            try Array(values.prefix(1_001)).withUnsafeBufferPointer { try w.append($0) }
        }
        try check(WatchWAV.Reader(url: cut).layout.samples == values.count, "stale header")
        try check(WatchWAV.repair(cut) == values.count + 1_001)
        try check(WatchWAV.Reader(url: cut).layout.samples == values.count + 1_001)

        // Another writer's layout (a LIST chunk before the audio) is left alone.
        let other = dir.appendingPathComponent("other.wav")
        var o = WatchWAV.header(rate: 24_000, dataBytes: 8)
        o.replaceSubrange(4..<8, with: withUnsafeBytes(of: UInt32(36 + 8 + 12).littleEndian) { Data($0) })
        o.insert(contentsOf: Data("LIST".utf8) + Data([4, 0, 0, 0]) + Data("INFO".utf8), at: 36)
        o += Data([1, 0, 2, 0, 3, 0, 4, 0, 9, 9])                         // 2 bytes beyond the declared audio
        try o.write(to: other)
        let repairedOther = try WatchWAV.repair(other)
        precondition(repairedOther == 4 && (try? Data(contentsOf: other)) == o, "repaired a foreign layout")
        try check(WatchWAV.Reader(url: other).samples(from: 0, count: 4) == [1, 2, 3, 4].map { Float($0) / 32_768 })

        // Version 2: the transcript rides after the audio; writing it again replaces it; iPhone strips it.
        let original = try Data(contentsOf: url)
        let segment = WatchPacket.Segment(start: 0.5, end: 6.5, text: "今天天氣很好")
        let t1 = WatchPacket.Transcript(text: "第一版", greedyText: "第一版", segmentTimes: [0.5, 6.5], segmentTexts: ["第一版"])
        let t2 = WatchPacket.Transcript(text: "今天天氣很好", greedyText: "今天天汽很好", segmentTimes: [0.5, 6.5],
                                        segmentTexts: ["今天天氣很好"])
        try WatchWAV.appendTranscript(t1, to: url)
        try WatchWAV.appendTranscript(t2, to: url)
        precondition(WatchWAV.transcript(in: url) == t2)
        let handle = try FileHandle(forReadingFrom: url)
        let chunks = try WatchWAV.chunks(handle, length: try handle.seekToEnd()).map(\.id)
        try handle.close()
        precondition(chunks == ["fmt ", "data", "bbtx"], "\(chunks)")
        try check(WatchWAV.Reader(url: url).samples(from: 0, count: values.count) == expected)
        let sha = try WatchPacket.digest(url)
        let header = WatchPacket(duration: Double(values.count) / 24_000, text: "", greedyText: "", decoder: "ctc+3gram",
                                 segments: [], audioSHA256: sha, transcriptInAudio: true)
        let meta = header.metadata
        precondition(meta["text"] == nil && meta["kind"] as? String == WatchPacket.longKind)
        guard let received = WatchPacket(metadata: meta), received == header,
              let full = received.with(WatchWAV.transcript(in: url)!) else { fatalError("version 2 round trip") }
        precondition(full.text == "今天天氣很好" && full.greedyText == "今天天汽很好" && full.segments == [segment])
        precondition(WatchPacket(metadata: full.metadata) == header, "version 2 metadata carries no transcript")
        var tooLong = t2; tooLong.segmentTimes = [0, 7]
        var outside = t2; outside.segmentTimes = [8, 9]
        precondition(received.with(tooLong) == nil && received.with(outside) == nil)
        var long = meta; long["duration"] = WatchPacket.maxDuration + 1
        precondition(WatchPacket(metadata: long) == nil)
        long["duration"] = 3_600.0
        precondition(WatchPacket(metadata: long)?.duration == 3_600)
        let short = WatchPacket(duration: 3, text: "好", greedyText: "好", decoder: "ctc", segments: [],
                                audioSHA256: sha)
        var shortMeta = short.metadata; shortMeta["duration"] = 20.0
        precondition(WatchPacket(metadata: shortMeta) == nil && short.with(t2) == nil, "version 1 stays short")
        try WatchWAV.stripTranscript(url)
        precondition((try? Data(contentsOf: url)) == original && WatchWAV.transcript(in: url) == nil, "strip")

        // Live caption: only the end, never starting inside a character.
        let vocab = [Data(), Data([0xe5]), Data([0x85, 0xac]), Data("館".utf8)]
        try check(FlashCTC.tail([1, 2, 3, 3], vocabulary: vocab, limit: 3) == "…館館")
        try check(FlashCTC.tail([3, 1, 2], vocabulary: vocab, limit: 2) == "…公")
        try check(FlashCTC.tail([1, 2, 3], vocabulary: vocab, limit: 3) == "公館")
        print("Long dictation file, crash repair, version 2 packets and live caption passed.")
    }
}
