#!/usr/bin/env python3
"""Compare matching debug benchmark runs. Reject incomplete data, then gate."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import unicodedata


def norm(x):
    return "".join(unicodedata.normalize("NFKC",x).casefold().split())

def edits(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        prev=row
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
    return row[-1]

def percentile(a,f):
    a=sorted(a)
    if not a:
        raise ValueError("no samples")
    return a[math.ceil(f*len(a))-1]

def summarize(report):
    if report.get("complete") is not True:
        raise ValueError("incomplete benchmark")
    rows={}
    for x in report["rows"]:
        key=(x["id"],x["repetition"])
        if key in rows:
            raise ValueError("duplicate case/repetition")
        if not 0<x["audioSeconds"]<=6.4:
            raise ValueError("invalid duration")
        if any(not math.isfinite(x["timing"][k]) or x["timing"][k]<0
               for k in ("wallSeconds","firstTokenSeconds","acousticSeconds","prefillSeconds","loadSeconds")):
            raise ValueError("invalid timing")
        if any(type(x["timing"][k]) is not str for k in ("text",)) or type(x["expected"]) is not str:
            raise ValueError("missing expected text")
        rows[key]=x
    return rows

def compare(base, candidate, min_warm=20, max_cer_pp=1.0, max_p95_ratio=1.05):
    a,b=summarize(base),summarize(candidate)
    if a.keys()!=b.keys() or base["id"]==candidate["id"]:
        raise ValueError("runs must have different IDs and identical case/repetition sets")
    warm=[k for k in a if k[1]>0]
    if len(warm)<min_warm:
        raise ValueError(f"need {min_warm} warm samples")
    am,bm=defaultdict(list),defaultdict(list)
    cases=defaultdict(lambda:[0,0,0])
    strict_fail=[]
    varied=[]
    for k, old in a.items():
        new=b[k]
        if old["expected"]!=new["expected"] or abs(old["audioSeconds"]-new["audioSeconds"])>0.001:
            raise ValueError(f"fixture mismatch: {k}")
        if old["thermal"]>=2 or new["thermal"]>=2:
            varied.append(k)
        ref=old["expected"]
        if k[0].startswith("strict/"):
            if norm(new["timing"]["text"])!=norm(ref):
                strict_fail.append(k[0])
        elif k[1]==1:
            lang=k[0].split("/",1)[0]
            nref, nt1, nt2 = map(norm,[ref,old["timing"]["text"],new["timing"]["text"]])
            cases[lang][0]+=edits(nref,nt1)
            cases[lang][1]+=edits(nref,nt2)
            cases[lang][2]+=max(1,len(nref))
        if k[1]>0:
            for stat in ("wallSeconds","firstTokenSeconds","acousticSeconds","prefillSeconds"):
                am[stat].append(old["timing"][stat]);bm[stat].append(new["timing"][stat])
            am["rtf"].append(old["timing"]["wallSeconds"]/old["audioSeconds"])
            bm["rtf"].append(new["timing"]["wallSeconds"]/new["audioSeconds"])
    timing={}
    for k in am:
        timing[k]={"baseline_median":statistics.median(am[k]),"candidate_median":statistics.median(bm[k]),
                   "baseline_p95":percentile(am[k],.95),"candidate_p95":percentile(bm[k],.95)}
    cer={k: {"baseline_percent":100*x/n,"candidate_percent":100*y/n,"change_pp":100*(y-x)/n}
         for k,(x,y,n) in cases.items()}
    p95=timing["wallSeconds"]
    first=timing["firstTokenSeconds"]
    stable=not varied
    usable=bool(cer) and any(k[0].startswith("strict/") for k in a) and "zh" in cer and "nan" in cer
    passed=(usable and stable and not strict_fail and all(v["change_pp"]<=max_cer_pp for v in cer.values())
            and p95["baseline_p95"]>0 and p95["candidate_p95"]<=max_p95_ratio*p95["baseline_p95"]
            and first["baseline_p95"]>0 and first["candidate_p95"]<=max_p95_ratio*first["baseline_p95"])
    return {"warm_samples":len(warm),"cer_by_group":cer,"strict_failures":sorted(set(strict_fail)),
            "thermally_unstable_rows":len(varied),"timings":timing,
            "gate_pass":passed,"candidate_fingerprint":candidate.get("modelFingerprint"),
            "comparison_device_verified":bool(base.get("deviceTag") and base.get("deviceTag")==candidate.get("deviceTag")
                 and base.get("fixtureFingerprint") and base.get("fixtureFingerprint")==candidate.get("fixtureFingerprint")
                 and base.get("physicalDevice") is True and candidate.get("physicalDevice") is True),
            "note":"Short-fixture gate only; does not certify 45-minute recording, power, or general accuracy."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path);p.add_argument("candidate",type=Path)
    ns=p.parse_args()
    result=compare(json.loads(ns.baseline.read_text()),json.loads(ns.candidate.read_text()))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result["gate_pass"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
