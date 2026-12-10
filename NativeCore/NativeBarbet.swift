import Foundation

#if canImport(MLX)
import MLX

/// Bound to the released 29-layer unscaled-RoPE Barbet graph.
/// Equations mirror upstream's Apache-2.0 MLX reference; this is not a generic LLM loader.
final class NativeBarbet {
    private struct Config: Decodable {
        let vocab_size: Int
        let hidden_size: Int
        let num_hidden_layers: Int
        let num_attention_heads: Int
        let num_key_value_heads: Int
        let head_dim: Int
        let global_attention_layers: [Int]
        let mamba_layers: [Int]
        let mamba_d_state: Int
        let mamba_d_conv: Int
        let mamba_expand: Int
        let rope_theta: Float
        let rms_norm_eps: Float
        let qk_norm: Bool
        let qk_logit_clip: Bool
        let attention_sink: Bool
        let tie_word_embeddings: Bool
        let asrx_mlx: PackageConfig
        struct PackageConfig: Decodable {
            let dtype: String
            let quantization: QuantConfig
        }
        struct QuantConfig: Decodable {
            let bits: Int
            let group_size: Int
            let mode: String
            let mixed_bits: Bool?
        }
    }
    private struct Cache {
        var offset = 0
        var keys = [Int: MLXArray](), values = [Int: MLXArray]()
        var conv = [Int: MLXArray](), ssm = [Int: MLXArray]()
        func arrays() -> [MLXArray] { Array(keys.values) + Array(values.values) + Array(conv.values) + Array(ssm.values) }
    }
    private let cfg: Config
    private struct PackedMatrix {
        let scales: MLXArray
        let biases: MLXArray
        let bits: Int
    }
    private let slots: [String: MLXArray]
    private let packed: [String: PackedMatrix]
    private let kernels: [Int: (w: MLXArray, b: MLXArray, a: MLXArray)]
    private let rope: MLXArray
    private let dtype: DType
    private let eos: Int32
    private let vocab: Int
    let tokenizer: PangolinBPE

    init(folder: URL, eos: Int32, vocab: Int) throws {
        let serialized = try Data(contentsOf: folder.appendingPathComponent("config.json"))
        let raw = try JSONSerialization.jsonObject(with: serialized) as? [String: Any]
        let config = try JSONDecoder().decode(Config.self, from: serialized)
        let g = Set(config.global_attention_layers), m = Set(config.mamba_layers)
        guard config.hidden_size == 1536, config.num_hidden_layers == 29,
              config.num_attention_heads == 16, config.num_key_value_heads == 2, config.head_dim == 128,
              config.mamba_d_state == 64, config.mamba_d_conv == 4, config.mamba_expand == 2,
              config.qk_norm, config.tie_word_embeddings, !config.qk_logit_clip, !config.attention_sink,
              g.isDisjoint(with: m), g.union(m) == Set(0..<29),
              raw?["rope_scaling"] == nil || raw?["rope_scaling"] is NSNull,
              [4, 8].contains(config.asrx_mlx.quantization.bits),
              [32, 64, 128].contains(config.asrx_mlx.quantization.group_size),
              config.asrx_mlx.quantization.mode == "affine",
              ["bfloat16","float16","float32"].contains(config.asrx_mlx.dtype),
              vocab > 0, vocab <= config.vocab_size, eos >= 0, Int(eos) < vocab
        else { throw NativeBlackBearError.incompatible("Barbet config") }
        cfg = config
        dtype = config.asrx_mlx.dtype == "bfloat16" ? .bfloat16 :
            config.asrx_mlx.dtype == "float16" ? .float16 : .float32
        self.eos = eos
        self.vocab = vocab
        tokenizer = try PangolinBPE(url: folder.appendingPathComponent("tokenizer.json"))
        let w = try loadArrays(url: folder.appendingPathComponent("model.safetensors"))
        let precision = dtype
        func verify(_ key: String, as dims: [Int]? = nil) throws {
            guard let a = w[key], dims == nil || a.shape == dims else {
                throw NativeBlackBearError.incompatible(key)
            }
        }
        let q = config.asrx_mlx.quantization
        var packedMatrices = [String: PackedMatrix]()
        func matrix(_ key: String, denseShape: [Int]? = nil) throws {
            try verify(key)
            guard let a = w[key], a.ndim == 2 else { throw NativeBlackBearError.incompatible(key) }
            if a.dtype != .uint32 {
                guard [.float16, .bfloat16, .float32].contains(a.dtype),
                      denseShape == nil || a.shape == denseShape else {
                    throw NativeBlackBearError.incompatible(key)
                }
                return
            }
            let prefix = String(key.dropLast(7))
            guard let scales = w[prefix+".scales"], let biases = w[prefix+".biases"],
                  scales.ndim == 2, biases.shape == scales.shape,
                  [.float16, .bfloat16, .float32].contains(scales.dtype),
                  [.float16, .bfloat16, .float32].contains(biases.dtype),
                  a.dim(0) == scales.dim(0), scales.dim(1) > 0 else {
                throw NativeBlackBearError.incompatible(key + " affine coefficients")
            }
            let width = scales.dim(1) * q.group_size
            let bits = a.dim(1) * 32 / width
            guard a.dim(1) * 32 == width * bits, [4, 8].contains(bits),
                  q.mixed_bits == true || bits == q.bits,
                  denseShape == nil || [a.dim(0), width] == denseShape else {
                throw NativeBlackBearError.incompatible(key + " packed shape")
            }
            packedMatrices[key] = PackedMatrix(scales:scales.dtype == .float32 ? scales : scales.asType(precision),
                                                biases:biases.dtype == .float32 ? biases : biases.asType(precision),bits:bits)
        }
        try matrix("embed_tokens.weight", denseShape: [cfg.vocab_size, cfg.hidden_size])
        try verify("norm.weight", as: [cfg.hidden_size])
        var ss = [Int: (w: MLXArray, b: MLXArray, a: MLXArray)]()
        for i in 0..<cfg.num_hidden_layers {
            let base = "layers.\(i)."
            for k in ["input_layernorm.weight","post_attention_layernorm.weight"] { try verify(base+k) }
            for k in ["gate_proj","up_proj","down_proj"] { try matrix(base+"mlp."+k+".weight") }
            let pre = base + "mixer."
            if m.contains(i) {
                for k in ["in_proj_z","in_proj_x","in_proj_b","in_proj_c","in_proj_dt","out_proj"] {
                    try matrix(pre+k+".weight")
                }
                for k in ["conv_x","conv_b","conv_c"] {
                    try verify(pre+k+".weight"); try verify(pre+k+".bias")
                }
                for k in ["norm.weight","A_log","D","dt_bias"] { try verify(pre+k) }
                let cw = concatenated(["conv_x","conv_b","conv_c"].map { w[pre+$0+".weight"]! }, axis: 0)
                let cb = concatenated(["conv_x","conv_b","conv_c"].map { w[pre+$0+".bias"]! }, axis: 0)
                ss[i] = (cw[0..., 0, 0...].asType(.float32), cb.asType(.float32), -exp(w[pre+"A_log"]!.asType(.float32)))
            } else {
                for k in ["q_proj","k_proj","v_proj","o_proj"] { try matrix(pre+k+".weight") }
                try verify(pre+"q_norm.weight"); try verify(pre+"k_norm.weight")
            }
        }
        kernels = ss
        packed = packedMatrices
        slots = w.mapValues { $0.dtype == .uint32 || $0.dtype == .float32 ? $0 : $0.asType(precision) }
        let inverse = (0..<(config.head_dim/2)).map { pow(config.rope_theta, -Float(2*$0) / Float(config.head_dim)) }
        rope = MLXArray(inverse)
    }

    private func weight(_ key: String) -> MLXArray { slots[key]! }
    private func lin(_ x: MLXArray, _ key: String) -> MLXArray {
        let w = weight(key)
        if let matrix = packed[key] {
            return quantizedMM(x, w, scales: matrix.scales, biases: matrix.biases,
                               groupSize: cfg.asrx_mlx.quantization.group_size, bits: matrix.bits)
        }
        return matmul(x, w.asType(x.dtype).transposed())
    }
    private func rms(_ x: MLXArray, _ key: String) -> MLXArray {
        let z = x.asType(.float32)
        let y = z * rsqrt(mean(z*z, axis: -1, keepDims: true) + cfg.rms_norm_eps)
        let w = weight(key).asType(dtype)
        return y.asType(dtype) * w
    }
    private func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }
    private func rotate(_ x: MLXArray) -> MLXArray {
        let half = cfg.head_dim/2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, 0..<half]], axis: -1)
    }
    private func attention(_ i: Int, _ x: MLXArray, _ c: inout Cache,
                           cosine co: MLXArray, sine si: MLXArray, mask: MLXArray?) -> MLXArray {
        let pre = "layers.\(i).mixer.", s = x.dim(0), hd = cfg.head_dim
        let nh = cfg.num_attention_heads, nk = cfg.num_key_value_heads
        var q = lin(x, pre+"q_proj.weight").reshaped(1,s,nh,hd).transposed(0,2,1,3)
        var k = lin(x, pre+"k_proj.weight").reshaped(1,s,nk,hd).transposed(0,2,1,3)
        var v = lin(x, pre+"v_proj.weight").reshaped(1,s,nk,hd).transposed(0,2,1,3)
        q = rms(q, pre+"q_norm.weight")
        k = rms(k, pre+"k_norm.weight")
        q = q * co + rotate(q) * si
        k = k * co + rotate(k) * si
        if let old = c.keys[i], let prev = c.values[i] {
            k = concatenated([old,k], axis: 2)
            v = concatenated([prev,v], axis: 2)
        }
        c.keys[i] = k; c.values[i] = v
        let out = scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0/sqrt(Float(hd)), mask: mask)
        return lin(out.transposed(0,2,1,3).reshaped(s,nh*hd), pre+"o_proj.weight")
    }
    private func mamba(_ i: Int, _ x: MLXArray, _ cache: inout Cache) -> MLXArray {
        let pre = "layers.\(i).mixer.", s = x.dim(0), hd = cfg.head_dim
        let inner = cfg.hidden_size * cfg.mamba_expand, heads = inner/hd, ns = cfg.mamba_d_state, groups = cfg.num_key_value_heads
        let projZ = lin(x, pre+"in_proj_z.weight")
        let projX = lin(x, pre+"in_proj_x.weight")
        let projB = lin(x, pre+"in_proj_b.weight")
        let projC = lin(x, pre+"in_proj_c.weight")
        let raw = concatenated([projX,projB,projC], axis: -1).asType(.float32)
        let kernel = kernels[i]!, width = cfg.mamba_d_conv
        let history = cache.conv[i] ?? MLXArray.zeros([width-1,raw.dim(1)], dtype: .float32)
        let full = concatenated([history,raw], axis: 0)
        var convolved = kernel.b
        for j in 0..<width { convolved = convolved + full[j..<(j+s), 0...] * kernel.w[0..., j] }
        cache.conv[i] = full[(full.dim(0)-(width-1))..., 0...]
        let cv = silu(convolved)
        let signal = cv[0...,0..<inner].reshaped(s,heads,hd)
        let b = repeated(cv[0...,inner..<(inner+groups*ns)].reshaped(s,groups,ns), count: heads/groups, axis: 1)
        let cc = repeated(cv[0...,(inner+groups*ns)...].reshaped(s,groups,ns), count: heads/groups, axis: 1)
        let steps = lin(x, pre+"in_proj_dt.weight").asType(.float32) + weight(pre+"dt_bias")
        let dt = logAddExp(steps, Float(0))
        var state = cache.ssm[i] ?? MLXArray.zeros([heads,hd,ns], dtype: .float32)
        let y: MLXArray
        if s == 1 {
            let decay = exp(dt[0,0...] * kernel.a)[0..., .newAxis, .newAxis]
            let stepSignal = (dt[0,0..., .newAxis] * signal[0,0...,0...])[0...,0..., .newAxis]
            state = state * decay + stepSignal * b[0,0..., .newAxis,0...]
            y = sum(state * cc[0,0..., .newAxis,0...], axis: -1)[.newAxis,0...,0...]
        } else {
            // Causal segment sum and SSM state, evaluated in bounded (<=64) prefill blocks.
            let cumulative = cumsum((dt * kernel.a).transposed(), axis: -1)
            let row = cumulative[0...,0..., .newAxis], col = cumulative[0..., .newAxis,0...]
            let ids = MLXArray(0..<s)
            let allowed = ids[.newAxis,0...] .<= ids[0..., .newAxis]
            let decay = exp(which(allowed, row-col, -Float.infinity))
            let bh = b.transposed(1,0,2), ch = cc.transposed(1,0,2)
            let xd = (signal * dt[0...,0..., .newAxis]).transposed(1,0,2)
            let interaction = matmul(ch,bh.transposed(0,2,1)) * decay
            let diagonal = matmul(interaction,xd)
            let prior = matmul(ch,state.transposed(0,2,1)) * exp(cumulative)[0...,0..., .newAxis]
            let last = cumulative[0...,s-1]
            let carry = exp(last[0..., .newAxis] - cumulative)
            let injected = matmul((xd * carry[0...,0..., .newAxis]).transposed(0,2,1), bh)
            state = state * exp(last)[0..., .newAxis, .newAxis] + injected
            y = (diagonal + prior).transposed(1,0,2)
        }
        cache.ssm[i] = state
        let withSkip = y + signal*weight(pre+"D")[.newAxis,0..., .newAxis]
        let gated = withSkip.reshaped(s,inner) * silu(projZ.asType(.float32))
        let grouped = gated.reshaped(s,groups,inner/groups)
        let normed = grouped * rsqrt(mean(grouped*grouped, axis: -1, keepDims: true) + Float(1e-5))
        let normalized = normed.asType(dtype).reshaped(s,inner) * weight(pre+"norm.weight").asType(dtype)
        return lin(normalized, pre+"out_proj.weight")
    }

    private func forward(_ x: MLXArray, _ c: inout Cache) -> MLXArray {
        var h = x.asType(dtype)
        let steps = x.dim(0), offset = c.offset
        let pos = MLXArray(offset..<(offset+steps))
        let half = pos.asType(.float32)[0..., .newAxis] * rope[.newAxis, 0...]
        let freq = concatenated([half, half], axis: -1)
        let co = cos(freq).asType(dtype), si = sin(freq).asType(dtype)
        let mask: MLXArray? = steps > 1
            ? which(MLXArray(0..<(offset+steps))[.newAxis, 0...] .<= pos[0..., .newAxis],
                    MLXArray(Float(0)).asType(dtype), MLXArray(-Float.infinity).asType(dtype))
            : nil
        for i in 0..<cfg.num_hidden_layers {
            let p = "layers.\(i)."
            let n = rms(h, p+"input_layernorm.weight")
            let mixed = kernels[i] != nil ? mamba(i,n,&c) : attention(i,n,&c,cosine:co,sine:si,mask:mask)
            h = h + mixed.asType(dtype)
            let q = rms(h,p+"post_attention_layernorm.weight")
            let gate = silu(lin(q,p+"mlp.gate_proj.weight"))
            let up = lin(q,p+"mlp.up_proj.weight")
            h = h + lin(gate*up,p+"mlp.down_proj.weight")
        }
        c.offset += x.dim(0)
        // Only the tail contributes logits. All cache updates above retain all rows.
        return rms(h[(steps-1)..<steps,0...],"norm.weight")
    }
    private func embed(_ ids: [Int32]) -> MLXArray {
        let key = "embed_tokens.weight", indices = MLXArray(ids)
        let rows = weight(key).take(indices,axis:0)
        guard let matrix = packed[key] else { return rows }
        // Gather compressed token rows first; never expand the whole tied matrix.
        return dequantized(rows,scales:matrix.scales.take(indices,axis:0),
                           biases:matrix.biases.take(indices,axis:0),
                           groupSize:cfg.asrx_mlx.quantization.group_size,bits:matrix.bits).asType(dtype)
    }
    struct Result {
        let text: String
        let rawIDs: [Int32]
        let prefillSeconds: Double
        let firstTokenSeconds: Double
        let totalSeconds: Double
    }
    func decode(audio: MLXArray, prefix: [Int32], suffix: [Int32], maxTokens: Int) throws -> Result {
        guard audio.ndim == 2, audio.dim(1) == cfg.hidden_size, audio.dim(0) > 0, audio.dim(0) <= 1024,
              !prefix.isEmpty, !suffix.isEmpty, prefix.count + suffix.count <= 512,
              prefix.allSatisfy({ $0 >= 0 && Int($0) < vocab }),
              suffix.allSatisfy({ $0 >= 0 && Int($0) < vocab })
        else { throw NativeBlackBearError.incompatible("decoder input") }
        let started = ProcessInfo.processInfo.systemUptime
        let prompt = concatenated([embed(prefix),audio.asType(dtype),embed(suffix)], axis: 0)
        var c = Cache(), tail: MLXArray?
        for offset in stride(from: 0, to: prompt.dim(0), by: 64) {
            try Task.checkCancellation()
            let stop = min(offset+64,prompt.dim(0))
            tail = forward(prompt[offset..<stop,0...],&c)
            eval(c.arrays()+[tail!])
        }
        let prefetched = ProcessInfo.processInfo.systemUptime
        var first: Double?
        var ids = [Int32](), raw = [Int32]()
        for _ in 0..<max(1,min(256,maxTokens)) {
            try Task.checkCancellation()
            let logits = lin(tail!,"embed_tokens.weight").asType(.float32)[0,0..<vocab]
            let token = argMax(logits).item(Int32.self)
            if first == nil { first = ProcessInfo.processInfo.systemUptime }
            raw.append(token)
            if token == eos { break }
            ids.append(token)
            if let (period, times) = Self.loop(ids) { ids.removeLast(period*(times-1)); break }
            tail = forward(embed([token]),&c)
        }
        let text = tokenizer.decode(ids)
        return Result(text:text,rawIDs:raw,prefillSeconds:prefetched-started,
                      firstTokenSeconds:(first ?? prefetched)-started,
                      totalSeconds:ProcessInfo.processInfo.systemUptime-started)
    }
    private static func loop(_ ids: [Int32]) -> (Int, Int)? {
        let n = ids.count, limit = min(64,n/5)
        guard limit > 0 else { return nil }
        for p in 1...limit {
            let k = p == 1 ? 16 : p <= 3 ? 8 : 5
            if n >= k*p && (0..<((k-1)*p)).allSatisfy({ ids[n-1-$0] == ids[n-1-$0-p] }) { return (p,k) }
        }
        return nil
    }
}
#endif
