#!/usr/bin/env python3
"""Compare the compiled Core ML encoder's output with PyTorch golden tensors on Mac."""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf
import coremltools as ct
from safetensors.numpy import load_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--audio",type=Path,action="append",required=True,help="16 kHz mono fixtures in reference order")
    args=p.parse_args()
    model=ct.models.CompiledMLModel(str(args.compiled),compute_units=ct.ComputeUnit.CPU_ONLY)
    ref=load_file(str(args.reference/"native-reference.safetensors"))
    for index, audio in enumerate(args.audio):
        data,sr=sf.read(audio,dtype="float32")
        assert sr==16000 and data.ndim==1 and 0<len(data)<=102400
        rounded=(np.clip(data,-1,1)*32767).astype(np.int16).astype(np.float32)/32768
        z=np.zeros((1,102400),dtype=np.float32)
        z[0,:len(data)]=rounded
        for task_id,task in [(0,"asr_zh"),(6,"correct"),(7,"qa_speech"),(8,"describe")]:
            result=model.predict({"pcm":z,"samples":np.array([len(data)],np.int32),"task":np.array([task_id],np.int32)})
            n=int(np.asarray(result["audio_frames"]).reshape(-1)[0])
            result=np.asarray(result["audio_embeddings"])[:,:n]
            expected=ref[f"clip{index}.audio.{task}"]
            assert result.shape==expected.shape and np.isfinite(result).all()
            diff=float(np.max(np.abs(result-expected)))
            print(json.dumps({"clip":index,"task":task,"frames":n,"max_abs":diff}),flush=True)
            assert diff<2e-3

if __name__=="__main__": main()
