#!/usr/bin/env python3
"""Count metadata payload bytes in a deterministic synthetic 45-minute run, not elapsed/device I/O."""
import argparse
import json
import math
import uuid


def model(duration=45*60, width=6.4, snapshot_every=32):
    if duration<=0 or not 1<=snapshot_every:
        raise ValueError("bad duration or checkpoint period")
    core=dict(title="長篇訪談",audio="sample.caf",status="inProgress",engine="BlackBear 裝置端",language="zh",glossary="臺北車站、OpenFormosa",
              id=str(uuid.UUID(int=1)), cues=[], progressSeconds=0,notes=[])
    current={**core,"transcriptionRun":str(uuid.UUID(int=2)),"transcriptionSettings":{"modelID":"sample-model","prompt":"請逐字轉錄"}}
    def size(x):
        return len(json.dumps(x,ensure_ascii=False,separators=(",",":")).encode())
    old=size(core);new=size(current)
    for i in range(math.ceil(duration/width)):
        start=i*width;end=min(duration,(i+1)*width)
        cue=dict(id=str(uuid.UUID(int=i+3)),start=start,end=end,flagged=False,
                 text="這是合成的臺灣語音逐字稿範例。每段保留原始時間戳，稍後可重新回聽。")
        core["cues"].append(cue)
        core["progressSeconds"]=current["progressSeconds"]=end
        old+=size(core)
        new+=size(dict(from_=start,to=end,cue=cue))
        if (i+1)%snapshot_every==0:
            new+=size(current)
    core["status"]=current["status"]="complete"
    old+=size(core);new+=size(current)
    return dict(duration_seconds=duration,windows=math.ceil(duration/width),
                legacy_payload_bytes=old,journal_payload_bytes=new,
                ratio=new/old,caveat="Synthetic UTF-8 JSON payload only, excludes filesystem overhead and device timings")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--minutes",type=int,default=45)
    args=p.parse_args()
    print(json.dumps(model(args.minutes*60),indent=2))
