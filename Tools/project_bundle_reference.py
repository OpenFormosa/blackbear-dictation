#!/usr/bin/env python3
"""Generate verifier tensors from the actual compiled encoder, preserving target texts."""
import argparse
import json
from pathlib import Path
import shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--audio",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    import coremltools as ct
    import numpy as np
    import soundfile as sf
    from safetensors.numpy import load_file,save_file
    tasks=["asr_zh","asr_nan","asr_auto","asr_en","asr_ja","asr_hak","correct","qa_speech","describe"]
    model=ct.models.CompiledMLModel(str(a.compiled),compute_units=ct.ComputeUnit.CPU_ONLY)
    reference=load_file(str(a.reference/"native-reference.safetensors"))
    manifest=json.loads((a.reference/"native-reference.json").read_text())
    prepared=[]
    for path in a.audio:
        data,sr=sf.read(path,dtype="float32")
        if sr!=16000 or data.ndim!=1 or not 0<len(data)<=102400: raise ValueError("expect 16 kHz mono fixtures")
        buf=np.zeros((1,102400),dtype=np.float32)
        buf[0,:len(data)]=(np.clip(data,-1,1)*32767).astype(np.int16).astype(np.float32)/32768
        prepared.append((buf,np.array([len(data)],np.int32)))
    result={}; errors={}
    for case in manifest["cases"]:
        key=case["audio"]
        if key in result: continue
        clip,_,task=key.split(".")
        audio,length=prepared[int(clip.removeprefix("clip"))]
        out=model.predict(dict(pcm=audio,samples=length,task=np.array([tasks.index(task)],np.int32)))
        frames=int(np.asarray(out["audio_frames"]).reshape(-1)[0])
        target=np.ascontiguousarray(np.asarray(out["audio_embeddings"])[:,:frames])
        if target.shape!=reference[key].shape or not np.all(np.isfinite(target)):
            raise ValueError(f"{key}: invalid compiled projection")
        result[key]=target
        errors[key]=float(np.max(np.abs(target-reference[key])))
    a.out.mkdir(parents=True,exist_ok=False)
    save_file(result,str(a.out/"native-reference.safetensors"))
    shutil.copyfile(a.reference/"native-reference.json",a.out/"native-reference.json")
    print(json.dumps(errors,indent=2))
if __name__=="__main__": main()
