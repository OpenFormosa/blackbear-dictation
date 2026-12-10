#!/usr/bin/env python3
"""Offline Core ML encoder experiments; this does not quantize activations."""
import argparse
import json
from pathlib import Path


def bytes_at(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=["w8","lut6"], default="w8")
    a = p.parse_args()
    if a.out.exists() or not (a.input/"Manifest.json").is_file() or a.out.suffix != ".mlpackage":
        p.error("provide a valid input and a new .mlpackage output")
    import coremltools as ct
    from coremltools.optimize import coreml as co
    source = ct.models.MLModel(str(a.input), skip_model_load=True)
    # Preserve recurrent dynamics, elementwise math, normalization, and the
    # spectral frontend unless they are fused into eligible conv/linear ops.
    if a.method == "w8":
        conf = co.OpLinearQuantizerConfig(mode="linear_symmetric",dtype="int8",
                                          granularity="per_channel",weight_threshold=8192)
        fn = co.linear_quantize_weights
    else:
        conf = co.OpPalettizerConfig(mode="kmeans", nbits=6, granularity="per_tensor",
                                     num_kmeans_workers=1, weight_threshold=8192)
        fn = co.palettize_weights
    cfg = co.OptimizationConfig(global_config=None)
    cfg.set_op_type("conv",conf)
    cfg.set_op_type("linear",conf)
    result = fn(source, config=cfg)
    sidecar=a.out.with_name(a.out.name+".candidate.json")
    if sidecar.exists():
        p.error("choose an output without an existing candidate sidecar")
    result.save(str(a.out))
    report={"method":a.method,"before_bytes":bytes_at(a.input),"after_bytes":bytes_at(a.out),
            "compute":"unchanged-float32","status":"candidate"}
    sidecar.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
