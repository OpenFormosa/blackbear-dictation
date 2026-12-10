"""Chunk-streaming BlackBear Flash for the Apple Watch Neural Engine.

Flash's encoder is chunk-causal: 640 ms attention chunks, a 2.56 s left window, causal convolutions and no look-ahead.
So the watch runs one fixed-shape step per 640 ms of audio while recording and caches, per layer, the last 128 keys
and values and the last 30 depthwise-convolution inputs. The frames a step emits are final: running every step equals
one full pass of the original model over the same audio (Tools/export_flash_watch.py checks this to 1e-3).

Step s emits encoder frames 32s-1 ... 32s+30 (frame -1 does not exist), which is exactly 640 ms chunk s+1 of the
original frame plan. It reads samples [15360s - 1440, 15360s + 15000): the 1440 earlier samples are the six log-Mel
frames the kernel-5 stride-2 input convolution looks back on. A step runs once chunk s is complete (15360(s+1)
samples); at the end of a recording the remaining, partial chunk runs as the last step with the original "tail chunk"
geometry. When that tail would hold a 33rd frame (its last 120 samples, 5 ms), those samples are dropped.

Two Core ML models, because one FP32 op keeps a whole Core ML graph off the Neural Engine:
  * FlashFront: the log-Mel front end in FP32 on the CPU. Its power spectrum overflows FP16 and its 1e-10 floor is
    below FP16's smallest value, so it cannot run on the Neural Engine without changing the features.
  * FlashWatch: the encoder and CTC head in FP16, laid out for the Neural Engine as Apple recommends: activations are
    (B, C, 1, S), every linear layer is a 1x1 convolution, attention runs per head with einsum. The depthwise kernel-31
    convolution is split into 11 + 10 + 10 taps: wider depthwise kernels fall back to the CPU.

`geometry` and `stream` are mirrored by WatchApp/FlashStream.swift; keep them in step.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RATE = 24000
WIN, HOP = 600, 240
CHUNK = 15360                 # 640 ms: the encoder's attention chunk
FRAMES = 32                   # 20 ms encoder frames per chunk
LEFT = 128                    # 2.56 s left attention window, in frames
KEYS = LEFT + FRAMES
CONV = 30                     # depthwise kernel 31: frames of history
MELS = 2 * FRAMES + 3         # log-Mel frames one step reads (input conv: kernel 5, stride 2)
CONTEXT = 6 * HOP             # samples before the chunk: six earlier log-Mel frames
WINDOW = (MELS - 1) * HOP + WIN   # 16440 samples per step
TAIL = CHUNK - 120            # a final chunk with this many samples or more would emit a 33rd frame
LEFT_SAMPLES = 61440          # attention window in samples (2.56 s)
MASKED = -1e4
TOPK = 8
LAYERS, DIM, HEADS = 4, 640, 10
VOCAB = 8192
CACHES = [f"{kind}{i}" for kind in "kvc" for i in range(LAYERS)]


# ------------------------------------------------------------------------------------------------ schedule + geometry
def usable(n: int) -> int:
    """Samples the stream decodes: all of them, except the last ≤ 5 ms when they would add a 33rd tail frame."""
    r = n % CHUNK
    return n - r + TAIL - 1 if r >= TAIL else n


def mel_frames(n: int) -> int:
    return 0 if n <= 0 else max(0, (n - WIN) // HOP + 1) + 1


def frame_count(n: int) -> int:
    """Encoder frames for n samples (the original model's output length)."""
    return (mel_frames(n) + 1) // 2


def steps(n: int) -> int:
    """Steps for a finished recording of n usable samples: every complete chunk plus the tail."""
    return n // CHUNK + 1 if n > 0 else 0


def _ends(frames, total):
    end = 480 * frames + WIN
    return end if total is None else np.minimum(end, total)


def _chunks(frames, end, total):
    if total is None:
        return -(-end // CHUNK)
    complete = 480 * frames + WIN <= total
    regular = complete & (end <= (total // CHUNK) * CHUNK)
    return np.where(regular, -(-end // CHUNK), total // CHUNK + 1)


def geometry(step: int, total: int | None = None) -> dict[str, np.ndarray]:
    """Inputs that place step `step` in the original frame plan. total=None: more audio follows (a regular step);
    otherwise `total` usable samples were recorded and this is the last step."""
    limit = math.inf if total is None else frame_count(total)
    mel = 64 * step - 6 + np.arange(MELS)
    mel_valid = (mel >= 0) & (mel < (math.inf if total is None else mel_frames(total)))
    q = 32 * step - 1 + np.arange(FRAMES)
    k = 32 * step - 1 - LEFT + np.arange(KEYS)
    qv, kv = (q >= 0) & (q < limit), (k >= 0) & (k < limit)
    eq, ek = _ends(q, total), _ends(k, total)
    cq, ck = _chunks(q, eq, total), _chunks(k, ek, total)
    # [keys, queries], as the (B, keys, 1, queries) score tensor on the Neural Engine.
    allowed = (ck[:, None] <= cq[None, :]) & (ek[:, None] >= eq[None, :] - LEFT_SAMPLES) & kv[:, None]
    allowed = np.where(qv[None, :], allowed, kv[:, None])   # unused queries: never an all-masked row
    delta = np.where(allowed, np.abs(eq[None, :] - ek[:, None]) / RATE, 0)
    # FP32 here; the Core ML step (and the watch) round the last three to the model's FP16 inputs.
    return {"mel_valid": mel_valid.astype(np.float32).reshape(1, 1, MELS),
            "frame_valid": qv.astype(np.float32).reshape(1, 1, 1, FRAMES),
            "attn_mask": np.where(allowed, 0, MASKED).astype(np.float32).reshape(1, KEYS, 1, FRAMES),
            "attn_delta": delta.astype(np.float32).reshape(1, KEYS, 1, FRAMES)}


def window(wave: np.ndarray, step: int, total: int) -> np.ndarray:
    """Samples [15360 step - 1440, + 16440) of the first `total` samples, zero outside."""
    out = np.zeros(WINDOW, dtype=np.float32)
    lo = step * CHUNK - CONTEXT
    a, b = max(lo, 0), min(lo + WINDOW, total)
    if b > a:
        out[a - lo:b - lo] = wave[a:b]
    return out[None]


FRONT_INPUTS = ["audio", "mel_valid"]
ENCODER_INPUTS = ["mel", "frame_valid", "attn_mask", "attn_delta", *CACHES]
FP16_INPUTS = ENCODER_INPUTS
DEPTHWISE_TAPS = [11, 10, 10]


def empty_caches() -> dict[str, np.ndarray]:
    return {name: np.zeros((1, DIM, 1, CONV if name[0] == "c" else LEFT), dtype=np.float32) for name in CACHES}


def stream(step_fn, wave: np.ndarray):
    """Run a whole clip through `step_fn` exactly as the watch does. step_fn(inputs) gets the front-end inputs, the
    geometry and the caches, and returns the encoder's outputs (top_ids and top_logprobs [1,k,1,32], blank_logprob [1,1,1,32],
    and each cache as `<name>_out`), in the encoder's (B, C, 1, S) layout.
    Returns (top_ids [T,k], top_logprobs [T,k], blank [T], usable samples)."""
    wave = np.clip(np.asarray(wave, dtype=np.float32), -1, 1)
    n = usable(len(wave))
    caches = empty_caches()
    ids, logp, blank = [], [], []
    last = steps(n) - 1
    for s in range(last + 1):
        total = n if s == last else None
        out = step_fn({"audio": window(wave, s, n), **geometry(s, total), **caches})
        caches = {name: np.asarray(out[name + "_out"]) for name in CACHES}
        q = 32 * s - 1 + np.arange(FRAMES)
        keep = (q >= 0) & (q < frame_count(n))
        ids.append(np.asarray(out["top_ids"])[0, :, 0].T[keep])
        logp.append(np.asarray(out["top_logprobs"], dtype=np.float32)[0, :, 0].T[keep])
        blank.append(np.asarray(out["blank_logprob"], dtype=np.float32)[0, 0, 0][keep])
    if not ids:
        return np.zeros((0, TOPK), np.int32), np.zeros((0, TOPK), np.float32), np.zeros(0, np.float32), n
    return np.concatenate(ids), np.concatenate(logp), np.concatenate(blank), n


# ------------------------------------------------------------------------------------------------ model
def _conv(linear: nn.Linear) -> nn.Conv2d:
    conv = nn.Conv2d(linear.in_features, linear.out_features, 1)
    conv.weight.data = linear.weight.detach().float()[:, :, None, None].clone()
    conv.bias.data = linear.bias.detach().float().clone()
    return conv


def _raw_conv(weight, bias) -> nn.Conv2d:
    conv = nn.Conv2d(weight.shape[1], weight.shape[0], 1)
    conv.weight.data = weight.detach().float()[:, :, None, None].clone()
    conv.bias.data = bias.detach().float().clone()
    return conv


class _Norm(nn.Module):
    """LayerNorm over channels of (B, C, 1, S); written out so Core ML fuses it into one layer_norm."""
    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        self.eps = norm.eps
        self.register_buffer("weight", norm.weight.detach().float().view(1, -1, 1, 1).clone())
        self.register_buffer("bias", norm.bias.detach().float().view(1, -1, 1, 1).clone())

    def forward(self, x):
        centered = x - x.mean(1, keepdim=True)
        variance = (centered * centered).mean(1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class StreamBlock(nn.Module):
    def __init__(self, block, prompt):
        super().__init__()
        self.norms = nn.ModuleList([_Norm(n) for n in block.norms])
        self.ff1 = nn.ModuleList([_conv(block.ff1[0]), _conv(block.ff1[3])])
        self.ff2 = nn.ModuleList([_conv(block.ff2[0]), _conv(block.ff2[3])])
        self.qkv, self.out = _conv(block.qkv), _conv(block.out)
        with torch.no_grad():
            # The instruction prompt is fixed, so its keys and values are constants: fold them into the query read-out
            # (640 -> 12 prompt tokens) and into the gamma/beta/gate projections (12 tokens -> 640/640/1).
            tk, tv = block.read_key(prompt), block.read_value(prompt)          # [12, 384]
            scale = tk.shape[-1] ** -0.5
            self.read = _raw_conv(tk @ block.read_query.weight * scale, tk @ block.read_query.bias * scale)
            self.gamma = _raw_conv(block.gamma.weight @ tv.T, block.gamma.bias)
            self.beta = _raw_conv(block.beta.weight @ tv.T, block.beta.bias)
            self.gate = _raw_conv(block.gate.weight @ tv.T, block.gate.bias)
            self.slopes = [-float(s) for s in F.softplus(block.relative_slope.float())]
        self.point_in, self.point_out = _conv(block.point_in), _conv(block.point_out)
        weight = block.depthwise.conv.weight.detach().float()[:, :, None]          # [640, 1, 1, 31]
        if weight.shape[-1] != sum(DEPTHWISE_TAPS):
            raise ValueError("unexpected depthwise kernel")
        self.depthwise = nn.ModuleList()
        start = 0
        for i, taps in enumerate(DEPTHWISE_TAPS):
            part = nn.Conv2d(DIM, DIM, (1, taps), groups=DIM, bias=i == 0)
            part.weight.data = weight[..., start:start + taps].clone()
            if i == 0:
                part.bias.data = block.depthwise.conv.bias.detach().float().clone()
            self.depthwise.append(part)
            start += taps

    def convolve(self, history):
        """The causal kernel-31 depthwise convolution over 30 cached + 32 new frames, as three narrow kernels."""
        out, start = 0, 0
        for part, taps in zip(self.depthwise, DEPTHWISE_TAPS):
            out = out + part(history[..., start:start + FRAMES + taps - 1])
            start += taps
        return out

    def attention(self, q, keys, values, mask, delta):
        hd = DIM // HEADS
        qh, kh, vh = q.split(hd, 1), keys.transpose(1, 3).split(hd, 3), values.split(hd, 1)
        heads = []
        for h in range(HEADS):
            score = torch.einsum("bchq,bkhc->bkhq", qh[h], kh[h]) * hd ** -0.5 + (mask + self.slopes[h] * delta)
            heads.append(torch.einsum("bkhq,bchk->bchq", score.softmax(1), vh[h]))
        return torch.cat(heads, 1)

    def forward(self, x, valid, mask, delta, k_cache, v_cache, c_cache):
        x = x + 0.5 * self.ff1[1](F.silu(self.ff1[0](self.norms[0](x))))
        n = self.norms[1](x)
        q, k, v = self.qkv(n).split(DIM, 1)
        read = self.read(n).softmax(1)
        q = q * (1 + 0.1 * self.gamma(read).tanh()) + 0.1 * self.beta(read).tanh()
        keys, values = torch.cat([k_cache, k], 3), torch.cat([v_cache, v], 3)
        x = x + self.out(self.attention(q, keys, values, mask, delta)) * (1 + 0.1 * self.gate(read).tanh())
        p = self.point_in(self.norms[2](x))
        # A frame that does not exist (before the start, after the end) is the original's zero padding.
        history = torch.cat([c_cache, p[:, :DIM] * p[:, DIM:].sigmoid() * valid], 3)
        x = x + self.point_out(F.silu(self.convolve(history)))
        x = x + 0.5 * self.ff2[1](F.silu(self.ff2[0](self.norms[3](x))))
        return self.norms[4](x), keys[..., FRAMES:], values[..., FRAMES:], history[..., FRAMES:]


def _check(model):
    cfg = model.config
    if (cfg.model_dim, cfg.attention_heads, cfg.blocks_per_stage, cfg.left_windows_ms, cfg.chunk_ms,
            cfg.win_length, cfg.hop_length, cfg.sample_rate, cfg.vocab_size) != \
            (DIM, HEADS, [LAYERS], [2560], 640, WIN, HOP, RATE, VOCAB):
        raise ValueError("unsupported Flash shape; this port is for the released 4-block CTC model")


class StreamFront(nn.Module):
    """FP32 log-Mel of one step's 16440 samples, normalised per frame like the original front end: [1, 128, 1, 67]."""
    def __init__(self, model):
        super().__init__()
        _check(model)
        n = torch.arange(WIN, dtype=torch.float64)
        k = torch.arange(WIN // 2 + 1, dtype=torch.float64)
        angle = 2 * math.pi * k[:, None] * n[None] / WIN
        hann = torch.hann_window(WIN, dtype=torch.float64)
        self.register_buffer("dft", (torch.cat([torch.cos(angle), -torch.sin(angle)]) * hann).float()[:, None])
        self.register_buffer("mel", model.frontend.mel_filters.float().T[:, :, None].contiguous())

    def forward(self, audio, mel_valid):
        spec = F.conv1d(audio[:, None], self.dft, stride=HOP)
        power = spec[:, :WIN // 2 + 1].square() + spec[:, WIN // 2 + 1:].square()
        mel = F.conv1d(power, self.mel).clamp_min(1e-10).log()
        centered = mel - mel.mean(1, keepdim=True)
        mel = centered / centered.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt() * mel_valid
        return mel[:, :, None]


class StreamFlash(nn.Module):
    """One 640 ms encoder step of a released Flash model (blackbear_flash.model.FlashModel), language fixed."""
    def __init__(self, model, language="zh"):
        super().__init__()
        _check(model)
        w = model.input_conv.conv.weight.detach().float()
        self.input_conv = nn.Conv2d(w.shape[1], w.shape[0], (1, w.shape[2]), stride=(1, 2))
        self.input_conv.weight.data = w[:, :, None].clone()
        self.input_conv.bias.data = model.input_conv.conv.bias.detach().float().clone()
        prompt = model.prompts[language].float()
        self.blocks = nn.ModuleList([StreamBlock(b, prompt) for b in model.stages[0]])
        self.ctc = _conv(model.ctc)

    def step(self, mel, frame_valid, attn_mask, attn_delta, *caches):
        x = self.input_conv(mel)
        updated = [], [], []
        for i, block in enumerate(self.blocks):
            x, k, v, c = block(x, frame_valid, attn_mask, attn_delta,
                               caches[i], caches[LAYERS + i], caches[2 * LAYERS + i])
            updated[0].append(k); updated[1].append(v); updated[2].append(c)
        return self.ctc(x), [t for group in updated for t in group]

    def forward(self, mel, frame_valid, attn_mask, attn_delta, *caches):
        """Outputs stay in the Neural Engine's (B, C, 1, S) layout: top_ids and top_logprobs [1, 8, 1, 32] (best
        first), blank_logprob [1, 1, 1, 32]. Reshaping them to rank 2 or 3 here moved the whole graph to the CPU."""
        logits, updated = self.step(mel, frame_valid, attn_mask, attn_delta, *caches)
        logp = logits.log_softmax(1)                                  # [1, 8192, 1, 32]
        top_logp, top_ids = logp.topk(TOPK, dim=1)
        return (top_ids.to(torch.int32), top_logp, logp[:, 0:1], *updated)


def coreml_step(front, encoder):
    """A `stream` step function for the two Core ML models, fed as the watch feeds them (FP16 encoder inputs)."""
    def run(inputs):
        mel = front.predict({k: np.asarray(inputs[k], dtype=np.float32) for k in FRONT_INPUTS})["mel"]
        feed = {k: np.asarray(mel if k == "mel" else inputs[k], dtype=np.float16) for k in ENCODER_INPUTS}
        return encoder.predict(feed)
    return run


def torch_step(front: StreamFront, encoder: StreamFlash, logits_out: list | None = None):
    """A `stream` step function running the PyTorch modules in FP32: the reference for the Core ML export."""
    def run(inputs):
        def t(name):
            return torch.from_numpy(np.asarray(inputs[name], dtype=np.float32))
        with torch.inference_mode():
            mel = front(t("audio"), t("mel_valid"))
            args = [mel] + [t(name) for name in ENCODER_INPUTS[1:]]
            logits, updated = encoder.step(*args)
            out = encoder(*args)
        if logits_out is not None:
            logits_out.append(logits[0, :, 0].T.numpy())
        result = {"top_ids": out[0].numpy(), "top_logprobs": out[1].numpy(), "blank_logprob": out[2].numpy()}
        result.update({name + "_out": x.numpy() for name, x in zip(CACHES, updated)})
        return result
    return run


# ------------------------------------------------------------------------------------------------ Swift fixture
FIXTURE_CASES = [(0, None), (1, None), (3, None), (4, None), (5, None), (12, None), (0, 700), (0, 2400), (0, 15239),
                 (1, 15360), (1, 30000), (2, 45959), (5, 76800), (6, 100000), (16, 245760), (19, 300000)]


def geometry_fixture() -> dict:
    """Checksums of `geometry` for Tests/WatchFlashChecks.swift (FlashStreamPlan.geometry must reproduce them)."""
    cases = []
    for step, total in FIXTURE_CASES:
        g = geometry(step, total)
        allowed = (g["attn_mask"].reshape(-1) == 0)
        distance = np.rint(g["attn_delta"].astype(np.float64).reshape(-1) * RATE).astype(np.int64)
        index = np.arange(1, allowed.size + 1, dtype=np.int64)
        cases.append({"step": step, "total": total,
                      "melValid": "".join("1" if v else "0" for v in g["mel_valid"].reshape(-1)),
                      "frameValid": "".join("1" if v else "0" for v in g["frame_valid"].reshape(-1)),
                      "allowedCount": int(allowed.sum()), "allowedWeighted": int((index * allowed).sum()),
                      "distanceWeighted": int((index * distance).sum())})
    return {"cases": cases}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Write the Swift geometry fixture.")
    parser.add_argument("--write-fixture", type=Path, required=True)
    path = parser.parse_args().write_fixture
    path.write_text(json.dumps(geometry_fixture(), indent=1) + "\n")
