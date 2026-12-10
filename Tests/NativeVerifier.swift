import Foundation
import CoreML
import MLX

struct NativeReference: Decodable {
    let vocab: Int
    let eos_id: Int32
    let suffix_ids: [Int32]
    let max_new_tokens: Int
    let cases: [Case]
    struct Case: Decodable {
        let name: String
        let audio: String
        let prefix_ids: [Int32]
        let greedy_ids_raw: [Int32]
        let instruction: String?
        let text: String
    }
}

@main struct NativeVerifier {
    static func main() throws {
        let ap = CommandLine.arguments
        guard ap.count == 3 || ap.count == 4,
              ap.count == 3 || ["--tokenizer-only","--profile-json"].contains(ap[3])
        else { throw NativeBlackBearError.incompatible("usage: NativeVerifier decoder-folder reference-folder [--tokenizer-only|--profile-json]") }
        let metricsMode = ap.count == 4 && ap[3] == "--profile-json"
        let model = URL(fileURLWithPath: ap[1],isDirectory: true)
        let root = URL(fileURLWithPath: ap[2],isDirectory: true)
        let ref = try JSONDecoder().decode(NativeReference.self, from: Data(contentsOf: root.appendingPathComponent("native-reference.json")))
        let tok = try PangolinBPE(url: model.appendingPathComponent("tokenizer.json"))
        guard try tok.encode("\n[/audio]\n<|assistant_channel|>") == ref.suffix_ids else {
            throw NativeBlackBearError.incompatible("token suffix")
        }
        for c in ref.cases {
            if let instruction = c.instruction {
                let got = try tok.encode("<|user_channel|>"+instruction+"\n\n[audio]\n")
                guard got == c.prefix_ids else {
                    print(c.name,"tokenizer differs",got,c.prefix_ids)
                    throw NativeBlackBearError.incompatible("tokenizer parity")
                }
            }
        }
        if ap.count == 4 && ap[3] == "--tokenizer-only" { print("tokenizer only completed"); return }
        let started = ProcessInfo.processInfo.systemUptime
        let decoder = try NativeBarbet(folder: model, eos: ref.eos_id, vocab: ref.vocab)
        let load = ProcessInfo.processInfo.systemUptime-started
        let arrays = try loadArrays(url: root.appendingPathComponent("native-reference.safetensors"))
        var exact = 0, text = 0
        var records = [[String:Any]]()
        for c in ref.cases {
            guard let tensor = arrays[c.audio], tensor.ndim == 3, tensor.dim(0) == 1
            else { throw NativeBlackBearError.incompatible(c.audio) }
            let result = try decoder.decode(audio: tensor[0,0...,0...], prefix: c.prefix_ids,
                                            suffix: ref.suffix_ids, maxTokens: ref.max_new_tokens)
            if result.rawIDs == c.greedy_ids_raw { exact += 1 }
            if result.text == c.text { text += 1 }
            if metricsMode {
                records.append(["case":c.name,"expected":c.text,"text":result.text,
                                "raw_token_match":result.rawIDs == c.greedy_ids_raw,
                                "token_count":result.rawIDs.count,"prefill_s":result.prefillSeconds,
                                "first_token_s":result.firstTokenSeconds,"decode_s":result.totalSeconds])
            } else {
                print(c.name, "raw tokens", result.rawIDs, "matches", result.rawIDs == c.greedy_ids_raw,
                      "output", result.text, "expected", c.text)
            }
        }
        if metricsMode {
            let data = try JSONSerialization.data(withJSONObject:["load_s":load,"records":records],
                                                  options:[.prettyPrinted,.sortedKeys])
            print(String(decoding:data,as:UTF8.self))
            return
        }
        print("Exact tokens", exact, "/", ref.cases.count, "exact text", text, "/",ref.cases.count)
        guard text == ref.cases.count else { throw NativeBlackBearError.incompatible("decoder parity") }
    }
}
