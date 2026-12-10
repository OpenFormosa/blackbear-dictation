import CoreML
import Foundation

struct NativePackManifest: Codable {
    let format: String
    let checkpoint: String
    let sample_rate: Int
    let sample_count: Int
    let hidden_size: Int
    let vocab: Int
    let eos_id: Int32
    let suffix_ids: [Int32]
    let tasks: [String]
    static let filename = "blackbear-native.json"
    static let taskOrder = ["asr_zh","asr_nan","asr_auto","asr_en","asr_ja","asr_hak","correct","qa_speech","describe"]
    static func read(_ root: URL) throws -> NativePackManifest {
        let r = try JSONDecoder().decode(Self.self, from: Data(contentsOf: root.appendingPathComponent(filename)))
        guard r.format == "blackbear-native-v1", r.sample_rate == 16000, r.sample_count == 102400,
              r.hidden_size == 1536, r.tasks == taskOrder, r.vocab == 114822, r.eos_id == 114690,
              r.suffix_ids == [10,25044,13092,93,10,114659]
        else { throw NativeBlackBearError.incompatible("release metadata") }
        return r
    }
}

final class NativeAcoustic {
    private let model: MLModel
    private let sampleCount: Int
    private let hidden: Int
    private let tasks: [String]
    // Owned exclusively by the inference actor (or the single-threaded verifier).
    private let pcmBuffer: MLMultiArray
    private let lengthBuffer: MLMultiArray
    private let modeBuffer: MLMultiArray
    private let input: MLDictionaryFeatureProvider
    private var priorLength = 0
    init(url: URL, sampleCount: Int, hidden: Int, tasks: [String], compute: MLComputeUnits = .all) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = compute
        let loadedModel = try MLModel(contentsOf: url, configuration: cfg)
        model = loadedModel
        self.sampleCount = sampleCount
        self.hidden = hidden
        self.tasks = tasks
        let i = loadedModel.modelDescription.inputDescriptionsByName
        let o = loadedModel.modelDescription.outputDescriptionsByName
        guard i["pcm"]?.multiArrayConstraint?.shape.map(\.intValue) == [1,sampleCount],
              i["pcm"]?.multiArrayConstraint?.dataType == .float32,
              i["samples"]?.multiArrayConstraint?.shape.map(\.intValue) == [1],
              i["task"]?.multiArrayConstraint?.shape.map(\.intValue) == [1],
              o["audio_embeddings"] != nil, o["audio_frames"] != nil
        else { throw NativeBlackBearError.incompatible("Core ML encoder I/O") }
        let x = try MLMultiArray(shape: [1,NSNumber(value: sampleCount)], dataType: .float32)
        let length = try MLMultiArray(shape: [1], dataType: .int32)
        let mode = try MLMultiArray(shape: [1], dataType: .int32)
        x.dataPointer.assumingMemoryBound(to: Float.self).update(repeating:0,count:sampleCount)
        pcmBuffer = x; lengthBuffer = length; modeBuffer = mode
        input = try MLDictionaryFeatureProvider(dictionary: ["pcm":x,"samples":length,"task":mode])
    }

    func project(_ pcm: [Float], task: String) throws -> (frames: Int, values: [Float]) {
        guard let taskIndex = tasks.firstIndex(of: task), !pcm.isEmpty, pcm.count <= sampleCount
        else { throw NativeBlackBearError.incompatible("acoustic task or window") }
        let ptr = pcmBuffer.dataPointer.assumingMemoryBound(to:Float.self)
        if pcm.count < priorLength {
            ptr.advanced(by:pcm.count).update(repeating:0,count:priorLength-pcm.count)
        }
        pcm.withUnsafeBufferPointer {
            if let source = $0.baseAddress { ptr.update(from: source, count: $0.count) }
        }
        priorLength = pcm.count
        lengthBuffer[0] = NSNumber(value:pcm.count)
        modeBuffer[0] = NSNumber(value:taskIndex)
        let output = try model.prediction(from: input)
        guard let emb = output.featureValue(for: "audio_embeddings")?.multiArrayValue,
              let n = output.featureValue(for: "audio_frames")?.multiArrayValue,
              n.count == 1 else { throw NativeBlackBearError.incompatible("Core ML result") }
        let frames = n[0].intValue, shape = emb.shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, shape[2] == hidden, frames > 0, frames <= shape[1]
        else { throw NativeBlackBearError.incompatible("Core ML output dimensions") }
        var values = [Float](); values.reserveCapacity(frames * hidden)
        let stride = emb.strides.map(\.intValue)
        if emb.dataType == .float32 {
            let data = emb.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<frames {
                if stride[2] == 1 { values.append(contentsOf: UnsafeBufferPointer(start: data.advanced(by: i*stride[1]), count: hidden)) }
                else { for c in 0..<hidden { values.append(data[i*stride[1]+c*stride[2]]) } }
            }
        } else {
            for i in 0..<frames { for c in 0..<hidden { values.append(emb[[0,NSNumber(value: i),NSNumber(value: c)]].floatValue) } }
        }
        guard values.allSatisfy(\.isFinite) else { throw NativeBlackBearError.incompatible("nonfinite acoustic values") }
        return (frames, values)
    }
}
