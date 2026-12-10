import AVFoundation
import CoreML
import Foundation

/// What the watch recognised, and how. Sent to iPhone with the audio so the phone can show what it is correcting.
struct FlashTranscript: Equatable {
    var text: String
    /// "ctc+3gram" when the beam search used the bundled token 3-gram LM; "ctc" for greedy CTC.
    var decoder: String
    var greedyText: String
    /// Pause-split, timestamped pieces of `text` (each at most 6.4 s) for correction on iPhone.
    var segments: [WatchPacket.Segment]
    var duration: Double
    /// Time from the end of the recording to the final text (the whole decode for an offline retry).
    var millis: Int
}

/// Streaming BlackBear Flash. While the watch records, every 640 ms of audio runs one step of the encoder on the
/// Neural Engine (Tools/flash_stream.py): the CTC frames it emits are final, and the CTC + 3-gram beam search moves
/// forward with them, so the text is on screen while the person speaks and stopping only decodes the last partial
/// chunk. A retry of a saved recording runs the very same steps. Memory does not grow with the recording: a step
/// keeps only the audio later steps read, and the encoder carries fixed-size caches.
actor FlashWatchEngine {
    /// The longest dictation (WatchPacket.maxDuration allows it); the streaming model itself has no length limit.
    static let maxSeconds = 2 * 3_600
    static let sampleRate = FlashStreamPlan.rate
    static let maxSamples = maxSeconds * sampleRate
    /// Tokens of running text shown while recording; the whole text is kept and shown at the end.
    static let liveTokens = 120
    static let format = "flash-stream/1"

    private struct LMManifest: Decodable {
        let format: String
        let alpha: Double
        let beta: Double
        let beam: Int
    }

    private struct ModelManifest: Decodable {
        let format: String?
        let sampleRate: Int
        let chunkSamples: Int?
        let topK: Int
        let modelSHA256: String?
    }

    /// Everything but the encoder: front end (CPU), vocabulary, LM.
    private struct Shared {
        let front: MLModel
        let vocabulary: [Data]
        let lm: FlashTrigram?
        let settings: FlashBeamSearch.Settings
        /// Model, app build and watchOS version: where the encoder ran well is remembered per fingerprint.
        let fingerprint: String
    }

    private struct Resources {
        let front: MLModel
        let encoder: MLModel
        let vocabulary: [Data]
        let lm: FlashTrigram?
        let settings: FlashBeamSearch.Settings

        init(_ shared: Shared, encoder: MLModel) {
            front = shared.front; self.encoder = encoder
            vocabulary = shared.vocabulary; lm = shared.lm; settings = shared.settings
        }
    }

    /// Where the encoder ended up and what loading it cost.
    struct LoadReport: Equatable, Sendable {
        var units: String          // "Neural Engine" or "CPU"
        var millis: Int            // the whole load, fallback included
        var stepMillis: Int        // one warm 640 ms step: front end, encoder and decoder
        var notes: [String]        // what happened on the way, e.g. a Neural Engine timeout
        var summary: String {
            "\(units), load \(millis) ms, step \(stepMillis) ms" + (notes.isEmpty ? "" : " (" + notes.joined(separator: "; ") + ")")
        }
    }

    /// A step has to finish within its own 640 ms of audio for the text to keep up with the speaker.
    static let stepBudgetMillis = 640

    /// One dictation in progress.
    private struct Session {
        var audio: [Float] = []          // samples from `offset` on: what later steps still read
        var offset = 0                   // absolute index of audio[0]
        var received = 0                 // samples received in total
        var step = 0                     // next step to run
        var caches: [String: MLMultiArray]
        var beam: FlashBeamSearch.Stream
        var greedy: [Int] = [], greedyFrames: [Int] = [], previous = 0
        var emitted = 0                  // CTC frames emitted
    }

    private static let caches = ["k", "v", "c"].flatMap { kind in (0..<FlashStreamPlan.layers).map { "\(kind)\($0)" } }
    private var loaded: Resources?
    private var report: LoadReport?
    private var loading: Task<Void, Error>?
    private var session: Session?
    /// Pins the encoder to one compute unit (diagnostics); nil chooses as described at `prepare`.
    private let forcedUnits: MLComputeUnits?

    init(encoderUnits: MLComputeUnits? = nil) { forcedUnits = encoderUnits }

    static var hasModel: Bool {
        ["FlashFront", "FlashWatch"].allSatisfy { Bundle.main.url(forResource: $0, withExtension: "mlmodelc") != nil } &&
            Bundle.main.url(forResource: "FlashVocabulary", withExtension: "json") != nil &&
            Bundle.main.url(forResource: "FlashWatchManifest", withExtension: "json") != nil
    }

    static var hasLanguageModel: Bool {
        Bundle.main.url(forResource: "FlashLM", withExtension: "bin") != nil &&
            Bundle.main.url(forResource: "FlashLMManifest", withExtension: "json") != nil
    }

    /// Loads every model once; the app calls this at launch and keeps them loaded.
    ///
    /// The encoder goes to the Neural Engine when it loads within a time limit and then runs a 640 ms step within
    /// 640 ms; otherwise to the CPU. The first Neural Engine load compiles the model on the watch, which can take
    /// minutes on older watches: past the limit the CPU takes over while that compile carries on in the background
    /// (Core ML caches it), and the next launch tries again. Three launches without the compile finishing, a failed
    /// load, or a CPU that is faster settle on the CPU for this model, app build and watchOS version.
    @discardableResult
    func prepare(progress: (@Sendable (String) -> Void)? = nil) async throws -> LoadReport {
        if loaded != nil, let report { return report }
        if let loading {
            try await loading.value
        } else {
            let task = Task { try await self.load(progress: progress) }
            loading = task
            defer { loading = nil }
            try await task.value
        }
        guard loaded != nil, let report else { throw FlashError.invalidModel }
        return report
    }

    private func ready() async throws -> Resources {
        if let loaded { return loaded }
        try await prepare()
        guard let loaded else { throw FlashError.invalidModel }
        return loaded
    }

    /// Starts a dictation; audio comes through `append`.
    func begin() async throws {
        let resources = try await ready()
        session = Session(caches: try Self.emptyCaches(), beam: FlashBeamSearch.Stream(lm: resources.lm, settings: resources.settings))
    }

    private static func emptyCaches() throws -> [String: MLMultiArray] {
        var caches: [String: MLMultiArray] = [:]
        for name in Self.caches {
            let length = name.hasPrefix("c") ? FlashStreamPlan.conv : FlashStreamPlan.left
            caches[name] = try Self.half([1, FlashStreamPlan.dim, 1, length], repeating: 0)
        }
        return caches
    }

    /// Adds 24 kHz mono samples and runs every step they complete. Returns the end of the running transcript
    /// (`FlashCTC.tail`) after a step when `live`, nil otherwise or when no step ran.
    func append(_ samples: [Float], live: Bool = true) throws -> String? {
        guard var current = session else { return nil }
        current.audio.append(contentsOf: samples.map { min(1, max(-1, $0)) })
        current.received += samples.count
        var ran = false
        guard let resources = loaded else { throw FlashError.invalidModel }
        while current.received >= (current.step + 1) * FlashStreamPlan.chunk {
            try Task.checkCancellation()
            try run(&current, total: nil, resources: resources)
            ran = true
        }
        session = current
        guard ran, live else { return nil }
        let running = resources.lm != nil ? current.beam.best(final: false).tokens : current.greedy
        return try FlashCTC.tail(running, vocabulary: resources.vocabulary, limit: Self.liveTokens)
    }

    /// Ends the dictation: runs the last, partial chunk and returns the final transcript.
    func finish() throws -> FlashTranscript {
        guard var current = session else { throw FlashError.recording }
        session = nil
        let started = Date()
        let total = FlashStreamPlan.usable(current.received)
        guard total >= 2_400 else { throw FlashError.emptyAudio }
        // usable() only ever drops samples of the last, still partial chunk, so every completed step stays valid.
        guard let resources = loaded else { throw FlashError.invalidModel }
        while current.step < FlashStreamPlan.steps(total) {
            try Task.checkCancellation()
            try run(&current, total: current.step == FlashStreamPlan.steps(total) - 1 ? total : nil, resources: resources)
        }
        let vocabulary = resources.vocabulary
        let duration = Double(total) / Double(Self.sampleRate)
        let greedy = try text(current.greedy)
        let decoded: (tokens: [Int], frames: [Int]) =
            resources.lm != nil ? current.beam.best(final: true) : (current.greedy, current.greedyFrames)
        return FlashTranscript(
            text: try text(decoded.tokens), decoder: resources.lm != nil ? "ctc+3gram" : "ctc", greedyText: greedy,
            segments: WatchPacket.segments(tokens: decoded.tokens, frames: decoded.frames, bytes: { vocabulary[$0] },
                                           duration: duration),
            duration: duration, millis: Int(Date().timeIntervalSince(started) * 1000))
    }

    func cancel() { session = nil }

    /// Recognises a saved recording (a retry) with the same steps, and the same 16-bit samples, as live dictation.
    /// Other mono 24 kHz files (tests, older builds) are read through AVAudioFile. `progress` gets the share done,
    /// 0...1, about every 10 seconds of audio.
    func transcribe(_ url: URL, progress: (@Sendable (Double) -> Void)? = nil) async throws -> FlashTranscript {
        let started = Date()
        let total: Int
        let read: (Int, Int) throws -> [Float]
        if let reader = try? WatchWAV.Reader(url: url), reader.layout.rate == Self.sampleRate {
            total = reader.layout.samples
            read = { try reader.samples(from: $0, count: $1) }
        } else {
            let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
            let format = file.processingFormat
            guard format.channelCount == 1, format.sampleRate == Double(Self.sampleRate) else { throw FlashError.recording }
            total = Int(file.length)
            read = { start, count in
                guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)) else {
                    throw FlashError.recording
                }
                file.framePosition = AVAudioFramePosition(start)
                try file.read(into: pcm, frameCount: AVAudioFrameCount(count))
                guard let data = pcm.floatChannelData?[0] else { return [] }
                return Array(UnsafeBufferPointer(start: data, count: Int(pcm.frameLength)))
            }
        }
        let length = min(total, Self.maxSamples)
        guard length >= 2_400 else { throw FlashError.emptyAudio }
        try await begin()
        do {
            var at = 0
            while at < length {
                let samples = try read(at, min(length - at, 16 * FlashStreamPlan.chunk))
                guard !samples.isEmpty else { break }
                _ = try append(samples, live: false)
                at += samples.count
                progress?(Double(at) / Double(length))
                await Task.yield()
            }
            var result = try finish()
            result.millis = Int(Date().timeIntervalSince(started) * 1000)
            return result
        } catch {
            session = nil
            throw error
        }
    }

    // MARK: - One step

    private func run(_ current: inout Session, total: Int?, resources: Resources) throws {
        let plan = FlashStreamPlan.self
        let s = current.step
        let geometry = plan.geometry(step: s, total: total)
        // Samples [15360 s - 1440, + 16440) of the recording (only the first `total` when it has ended), zero outside.
        let audio = try MLMultiArray(shape: [1, NSNumber(value: plan.window)], dataType: .float32)
        let lo = s * plan.chunk - plan.context, end = total ?? current.received
        audio.withUnsafeMutableBufferPointer(ofType: Float.self) { values, _ in
            for i in 0..<plan.window {
                let a = lo + i
                values[i] = a >= 0 && a < end && a >= current.offset ? current.audio[a - current.offset] : 0
            }
        }
        let melValid = try MLMultiArray(shape: [1, 1, NSNumber(value: plan.mels)], dataType: .float32)
        melValid.withUnsafeMutableBufferPointer(ofType: Float.self) { values, _ in
            for i in 0..<plan.mels { values[i] = geometry.melValid[i] ? 1 : 0 }
        }
        let front = try resources.front.prediction(from: MLDictionaryFeatureProvider(
            dictionary: ["audio": audio, "mel_valid": melValid]))
        guard let mel = front.featureValue(for: "mel")?.multiArrayValue else { throw FlashError.invalidModel }

        var inputs: [String: Any] = ["mel": mel]
        inputs["frame_valid"] = try Self.half([1, 1, 1, plan.frames], geometry.frameValid.map { $0 ? 1 : 0 })
        inputs["attn_mask"] = try Self.half([1, plan.keys, 1, plan.frames], geometry.allowed.map { $0 ? 0 : plan.masked })
        // Same rounding as Tools/flash_stream.py: Double -> Float -> Float16.
        inputs["attn_delta"] = try Self.half([1, plan.keys, 1, plan.frames],
                                             geometry.distance.map { Float(Double($0) / Double(plan.rate)) })
        for (name, cache) in current.caches { inputs[name] = cache }
        let out = try resources.encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
        for name in Self.caches {
            guard let next = out.featureValue(for: name + "_out")?.multiArrayValue else { throw FlashError.invalidModel }
            current.caches[name] = next
        }
        let frames = try Self.frames(out, valid: geometry.frameValid)
        current.beam.push(frames)
        for t in 0..<frames.count {
            let id = Int(frames.ids[t * frames.k])
            if id != 0 && id != current.previous { current.greedy.append(id); current.greedyFrames.append(current.emitted) }
            current.previous = id
            current.emitted += 1
        }
        current.step += 1
        // Later steps read from 15360 (s + 1) - 1440 on.
        let keepFrom = current.step * plan.chunk - plan.context
        if keepFrom > current.offset {
            let drop = min(keepFrom - current.offset, current.audio.count)
            current.audio.removeFirst(drop)
            current.offset += drop
        }
    }

    /// The emitted frames of one step, read through the output strides ((B, C, 1, S) layout, possibly padded).
    private static func frames(_ out: MLFeatureProvider, valid: [Bool]) throws -> FlashFrames {
        guard let ids = out.featureValue(for: "top_ids")?.multiArrayValue,
              let logp = out.featureValue(for: "top_logprobs")?.multiArrayValue,
              let blank = out.featureValue(for: "blank_logprob")?.multiArrayValue else { throw FlashError.invalidModel }
        let shape = ids.shape.map(\.intValue), plan = FlashStreamPlan.self
        guard shape.count == 4, shape[0] == 1, shape[1] > 0, shape[2] == 1, shape[3] == plan.frames,
              logp.shape.map(\.intValue) == shape, blank.shape.map(\.intValue) == [1, 1, 1, plan.frames],
              ids.dataType == .int32 else { throw FlashError.invalidModel }
        let k = shape[1]
        let idStride = ids.strides.map(\.intValue), lpStride = logp.strides.map(\.intValue)
        let blankStride = blank.strides.map(\.intValue)
        let idPointer = ids.dataPointer.assumingMemoryBound(to: Int32.self)
        var outIDs: [Int32] = [], outLogp: [Float] = [], outBlank: [Float] = []
        for t in 0..<plan.frames where valid[t] {
            for j in 0..<k {
                let id = idPointer[j * idStride[1] + t * idStride[3]]
                guard id >= 0, id < 8_192 else { throw FlashError.invalidModel }
                outIDs.append(id)
                outLogp.append(float(logp, j * lpStride[1] + t * lpStride[3]))
            }
            outBlank.append(float(blank, t * blankStride[3]))
        }
        return FlashFrames(count: outBlank.count, k: k, ids: outIDs, logp: outLogp, blank: outBlank)
    }

    private static func float(_ array: MLMultiArray, _ offset: Int) -> Float {
        switch array.dataType {
        case .float16: Float(array.dataPointer.assumingMemoryBound(to: Float16.self)[offset])
        case .double: Float(array.dataPointer.assumingMemoryBound(to: Double.self)[offset])
        default: array.dataPointer.assumingMemoryBound(to: Float.self)[offset]
        }
    }

    private static func half(_ shape: [Int], _ values: [Float]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            for i in 0..<values.count { buffer[i] = Float16(values[i]) }
        }
        return array
    }

    private static func half(_ shape: [Int], repeating value: Float) throws -> MLMultiArray {
        try half(shape, [Float](repeating: value, count: shape.reduce(1, *)))
    }

    private func text(_ tokens: [Int]) throws -> String {
        guard let loaded else { throw FlashError.invalidModel }
        return try FlashCTC.text(tokens, vocabulary: loaded.vocabulary)
    }

    // MARK: - Resources

    /// Front end, vocabulary and LM, checked against their manifests.
    private func sharedResources() throws -> Shared {
        guard let frontURL = Bundle.main.url(forResource: "FlashFront", withExtension: "mlmodelc"),
              let vocabURL = Bundle.main.url(forResource: "FlashVocabulary", withExtension: "json"),
              let manifestURL = Bundle.main.url(forResource: "FlashWatchManifest", withExtension: "json") else {
            throw FlashError.missingModel
        }
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: Data(contentsOf: manifestURL))
        guard manifest.format == Self.format, manifest.sampleRate == Self.sampleRate,
              manifest.chunkSamples == FlashStreamPlan.chunk, manifest.topK > 0 else { throw FlashError.invalidModel }
        let vocab = try JSONDecoder().decode([Data].self, from: Data(contentsOf: vocabURL))
        guard vocab.count == 8_192, vocab[0].isEmpty else { throw FlashError.invalidModel }
        var lm: FlashTrigram?
        var settings = FlashBeamSearch.Settings()
        if let lmURL = Bundle.main.url(forResource: "FlashLM", withExtension: "bin"),
           let lmManifestURL = Bundle.main.url(forResource: "FlashLMManifest", withExtension: "json") {
            let lmManifest = try JSONDecoder().decode(LMManifest.self, from: Data(contentsOf: lmManifestURL))
            guard lmManifest.format == "BBLM/1", (0...4).contains(lmManifest.alpha), (-5...10).contains(lmManifest.beta),
                  (1...64).contains(lmManifest.beam) else { throw FlashError.invalidModel }
            settings.alpha = lmManifest.alpha
            settings.beta = lmManifest.beta
            settings.beam = lmManifest.beam
            lm = try FlashTrigram(contentsOf: lmURL)
        }
        // The FP32 log-Mel front end is small and belongs on the CPU.
        let frontConfig = MLModelConfiguration()
        frontConfig.computeUnits = .cpuOnly
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "?"
        let fingerprint = "\((manifest.modelSHA256 ?? "?").prefix(16))/\(build)/\(ProcessInfo.processInfo.operatingSystemVersionString)"
        return Shared(front: try MLModel(contentsOf: frontURL, configuration: frontConfig), vocabulary: vocab, lm: lm,
                      settings: settings, fingerprint: fingerprint)
    }

    private func load(progress: (@Sendable (String) -> Void)?) async throws {
        let started = Date()
        func millis(_ since: Date) -> Int { Int(Date().timeIntervalSince(since) * 1000) }
        let shared = try sharedResources()
        guard let encoderURL = Bundle.main.url(forResource: "FlashWatch", withExtension: "mlmodelc") else {
            throw FlashError.missingModel
        }
        let key = "FlashEncoder/" + shared.fingerprint
        let defaults = UserDefaults.standard
        var record = defaults.dictionary(forKey: key) ?? [:]
        let choice = forcedUnits.map { $0 == .cpuOnly ? "cpu" : "ane" } ?? (record["choice"] as? String ?? "")
        func remember() { if forcedUnits == nil { defaults.set(record, forKey: key) } }
        var notes: [String] = []
        func note(_ line: String) { notes.append(line); progress?(line) }

        var neuralStep: Int?
        if choice != "cpu" {
            // A first load compiles for the Neural Engine; a later one reads Core ML's cache.
            let limit: Double = forcedUnits != nil ? 1_800 : (choice == "ane" ? 60 : 45)
            progress?("Neural Engine: loading, limit \(Int(limit)) s")
            let since = Date()
            switch await Self.load(encoderURL, units: .cpuAndNeuralEngine, within: limit) {
            case .loaded(let model):
                let candidate = Resources(shared, encoder: model)
                let step = try measureStep(candidate)
                note("Neural Engine: load \(millis(since)) ms, step \(step) ms")
                if step <= Self.stepBudgetMillis || forcedUnits != nil {
                    record["choice"] = "ane"; record["timeouts"] = 0; remember()
                    loaded = candidate
                    report = LoadReport(units: "Neural Engine", millis: millis(started), stepMillis: step, notes: notes)
                    return
                }
                neuralStep = step
            case .failed(let error):
                note("Neural Engine: failed after \(millis(since)) ms: \(error.localizedDescription)")
                record["choice"] = "cpu"; remember()
            case .timedOut(let compiling):
                let timeouts = (record["timeouts"] as? Int ?? 0) + 1
                record["timeouts"] = timeouts
                if timeouts >= 3 { record["choice"] = "cpu" }
                remember()
                note("Neural Engine: not loaded after \(Int(limit)) s (try \(timeouts) of 3)")
                // The compile carries on; once Core ML has cached it, the next launch loads it quickly.
                if forcedUnits == nil {
                    Task.detached {
                        guard (try? await compiling.value) != nil else { return }
                        var finished = UserDefaults.standard.dictionary(forKey: key) ?? [:]
                        finished["choice"] = ""; finished["timeouts"] = 0
                        UserDefaults.standard.set(finished, forKey: key)
                        progress?("Neural Engine: background compile finished; next launch uses it")
                    }
                }
            }
        }

        progress?("CPU: loading")
        let since = Date()
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let cpu = Resources(shared, encoder: try await MLModel.load(contentsOf: encoderURL, configuration: config))
        let step = try measureStep(cpu)
        note("CPU: load \(millis(since)) ms, step \(step) ms")
        if let neuralStep, neuralStep < step,
           let model = try? await MLModel.load(contentsOf: encoderURL, configuration: Self.configuration(.cpuAndNeuralEngine)) {
            // Both miss the budget and the Neural Engine is the faster one (its compile is cached by now).
            record["choice"] = "ane"; remember()
            loaded = Resources(shared, encoder: model)
            report = LoadReport(units: "Neural Engine", millis: millis(started), stepMillis: neuralStep, notes: notes)
            return
        }
        if neuralStep != nil { record["choice"] = "cpu"; remember() }
        loaded = cpu
        report = LoadReport(units: "CPU", millis: millis(started), stepMillis: step, notes: notes)
    }

    private static func configuration(_ units: MLComputeUnits) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        config.computeUnits = units
        return config
    }

    private enum Outcome {
        case loaded(MLModel)
        case failed(Error)
        /// Still loading at the limit; the task keeps going.
        case timedOut(Task<MLModel, Error>)
    }

    /// Loads a model, waiting at most `seconds`. Core ML cannot cancel a load, so past the limit it carries on.
    private static func load(_ url: URL, units: MLComputeUnits, within seconds: Double) async -> Outcome {
        let config = configuration(units)
        let task = Task.detached(priority: .userInitiated) { try await MLModel.load(contentsOf: url, configuration: config) }
        let once = Once()
        return await withCheckedContinuation { continuation in
            let timer = Task.detached {
                try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
                if once.claim() { continuation.resume(returning: .timedOut(task)) }
            }
            Task.detached {
                let outcome: Outcome
                do { outcome = .loaded(try await task.value) } catch { outcome = .failed(error) }
                if once.claim() { timer.cancel(); continuation.resume(returning: outcome) }
            }
        }
    }

    private final class Once: @unchecked Sendable {
        private let lock = NSLock()
        private var claimed = false
        func claim() -> Bool {
            lock.lock(); defer { lock.unlock() }
            if claimed { return false }
            claimed = true
            return true
        }
    }

    /// Milliseconds of one warm 640 ms step (front end, encoder, decoder) on silence. The first step is not
    /// counted: the first prediction of a fresh model finishes its loading.
    private func measureStep(_ resources: Resources) throws -> Int {
        var trial = Session(caches: try Self.emptyCaches(), beam: FlashBeamSearch.Stream(lm: resources.lm, settings: resources.settings))
        trial.audio = [Float](repeating: 0, count: 2 * FlashStreamPlan.chunk)
        trial.received = trial.audio.count
        try run(&trial, total: nil, resources: resources)
        let started = Date()
        try run(&trial, total: nil, resources: resources)
        return Int(Date().timeIntervalSince(started) * 1000)
    }

    /// Frees the models (diagnostics only: the app keeps them for its whole life).
    func unload() {
        loaded = nil
        report = nil
        session = nil
    }
}
