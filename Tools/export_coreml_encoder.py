#!/usr/bin/env python3
"""Export the released acoustic model and bridge as an iOS Core ML ML Program."""
import argparse
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-src", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--frames-seconds", type=float, default=6.4)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path.")
    if not (args.model / "acoustic.safetensors").is_file():
        p.error("Use a fully downloaded snapshot.")
    sys.path.insert(0, str(args.upstream_src.resolve(strict=True)))
    import torch
    from torch import nn
    import torch.nn.functional as F
    import coremltools as ct
    import numpy as np
    # coremltools 9.0 still calls int()/float() on a compile-time
    # one-element shape array; newer NumPy requires explicit scalar extraction.
    from coremltools.converters.mil.frontend.torch import ops as torch_ops
    from coremltools.converters.mil import Builder as mb
    original_cast = torch_ops._cast
    def scalar_cast(context, node, dtype, dtype_name):
        x = torch_ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const() and isinstance(x.val, np.ndarray) and x.val.size == 1:
            context.add(mb.const(val=dtype(x.val.item()), name=node.name), node.name)
        else:
            original_cast(context, node, dtype, dtype_name)
    torch_ops._cast = scalar_cast
    from blackbear_ice.api import BlackBearASR, load_audio
    from blackbear_ice.training.twtrain import TASKS
    from blackbear_ice.training.batched import FramePlan, polyphase_kernel, encoder_forward

    torch.set_num_threads(4)
    bb = BlackBearASR.from_pretrained(str(args.model.resolve()), device="cpu")
    cfg = bb.core.encoder.config
    n_input = round(args.frames_seconds * 16_000)
    n_output = (n_input * 3 + 1) // 2
    win, hop = cfg.win_length, cfg.hop_length
    frames = (n_output - win) // hop + 2
    total = (frames - 1) * hop + win
    names = ["asr_zh", "asr_nan", "asr_auto", "asr_en", "asr_ja", "asr_hak", "correct", "qa_speech", "describe"]

    class Acoustic(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = bb.core.encoder
            self.bridge = bb.core.bridge
            ts = [bb.core.conditioner(TASKS[t][0] or "", TASKS[t][1]).acoustic_tokens[0].detach() for t in names]
            width = max(t.shape[0] for t in ts)
            self.register_buffer("cond", torch.stack([F.pad(t, (0, 0, 0, width-t.shape[0])) for t in ts]))
            self.register_buffer("cond_counts", torch.tensor([t.shape[0] for t in ts], dtype=torch.int32))
            self.register_buffer("cond_steps", torch.arange(width, dtype=torch.int32).reshape(1, width))
            kernel, _, _ = polyphase_kernel(16000, 24000)
            self.register_buffer("poly", kernel)
            self.register_buffer("idx", torch.arange(n_input, dtype=torch.int32).reshape(1,n_input))
            self.register_buffer("sample_steps", torch.arange(total, dtype=torch.int32).reshape(1,total))
            self.register_buffer("frame_steps", torch.arange(frames, dtype=torch.int32).reshape(1,frames))
            starts = self.frame_steps * hop
            self.register_buffer("win_index", (starts.transpose(0, 1) + torch.arange(win).reshape(1, win)).flatten())
            k = torch.arange(win//2+1, dtype=torch.float64).reshape(1,-1)
            j = torch.arange(win, dtype=torch.float64).reshape(-1,1)
            phase = (2 * torch.pi / win) * (j * k)
            window = self.encoder.frontend.window.detach().float().reshape(-1,1)
            self.register_buffer("cos_dft", (torch.cos(phase).float() * window).contiguous())
            self.register_buffer("sin_dft", (torch.sin(phase).float() * window).contiguous())
            self.register_buffer("mel_filter", self.encoder.frontend.mel_filters.detach().float())

        def forward(self, pcm, n_src, task_index):
            n_out = torch.div(n_src * 3 + 1, 2, rounding_mode="floor")
            n_frames = torch.clamp(torch.div(n_out-win, hop, rounding_mode="floor")+1, min=0)+1
            start = self.frame_steps * hop
            rep = torch.minimum(start + win, n_out.reshape(1,1))
            complete = rep-start == win
            center = torch.div(torch.clamp(rep-1, min=0) * 2, 3, rounding_mode="floor")
            need = center + 17
            avail = torch.div(torch.minimum(need, n_src.reshape(1,1)) * 3 + 1, 2, rounding_mode="floor")
            step = cfg.chunk_ms * 24
            last_chunk = torch.div(n_out.reshape(1,1), step, rounding_mode="floor")
            regular = complete & (need <= n_src.reshape(1,1)) & (avail <= last_chunk * step)
            chunk = torch.where(regular, torch.div(avail+step-1,step,rounding_mode="floor"), last_chunk+1)
            valid = self.frame_steps < n_frames.reshape(1,1)
            big = torch.full_like(rep, 100000000)
            plan = FramePlan(n_out, n_frames, torch.where(valid, rep, big), torch.where(valid, chunk, big))
            raw = pcm * (self.idx < n_src.reshape(1,1)).float()
            y = F.conv1d(F.pad(raw[:,None], (15, 20)), self.poly, stride=2)[:, :, :((n_output+2)//3)]
            y = y.transpose(1,2).reshape(1,-1)
            y = F.pad(y,(0,max(0,total-y.shape[1])))[:,:total]
            y = y * (self.sample_steps < n_out.reshape(1,1)).float()
            f = torch.index_select(y, 1, self.win_index).reshape(1, frames, win)
            rr, ii = f @ self.cos_dft, f @ self.sin_dft
            logmel = (rr.square()+ii.square()) @ self.mel_filter
            logmel = logmel.clamp_min(1e-10).log()
            z = logmel - logmel.mean(-1, keepdim=True)
            mel = z / z.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-5)
            ins = torch.index_select(self.cond, 0, task_index)
            mask = self.cond_steps < torch.index_select(self.cond_counts, 0, task_index).reshape(1,1)
            out = encoder_forward(self.encoder, mel*valid[:,:,None], plan, ins, mask)
            return self.bridge.layers(out["h12"]) * self.bridge.scale, out["n12"].to(torch.int32)

    net = Acoustic().eval()
    test = torch.zeros(1,n_input)
    n = n_input
    if args.fixture:
        wave = load_audio(args.fixture.resolve(strict=True))
        n = min(n_input,len(wave))
        test[:, :n] = torch.from_numpy(wave[:n].copy()).float()/32768
    sample = test, torch.tensor([n],dtype=torch.int32), torch.tensor([0],dtype=torch.int32)
    with torch.no_grad():
        ref = net(*sample)
        if args.fixture:
            expected = bb._audio_embeddings(wave[:n], names[0])
            trimmed = ref[0][:,:int(ref[1].item())]
            assert trimmed.shape == expected.shape
            error = (trimmed-expected).abs().max().item()
            print(f"Acoustic before conversion: {trimmed.shape}, max_abs={error}", flush=True)
            assert error < 0.02, error
        trace = torch.jit.trace(net, sample, check_trace=False)
    prog = ct.convert(trace,
        inputs=[ct.TensorType(name="pcm", shape=test.shape, dtype=np.float32),
                ct.TensorType(name="samples", shape=(1,), dtype=np.int32),
                ct.TensorType(name="task", shape=(1,), dtype=np.int32)],
        outputs=[ct.TensorType(name="audio_embeddings",dtype=np.float32), ct.TensorType(name="audio_frames",dtype=np.int32)],
        minimum_deployment_target=ct.target.iOS18, convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32, compute_units=ct.ComputeUnit.CPU_ONLY,
        skip_model_load=True)
    prog.save(str(args.out))
    print(f"Exported {args.out} ({n_input} PCM samples, tasks {names})", flush=True)

if __name__ == "__main__":
    main()
