#!/usr/bin/env python3
"""Score a shared local field-test sheet without comparing Hanji+TL against Mandarin CER."""
import argparse
import json
from pathlib import Path
import re
import unicodedata


def normalize(value):
    return "".join(unicodedata.normalize("NFKC",value).casefold().split())


def has_form(variants,output):
    # Keep real word boundaries for English while matching full/halfwidth forms.
    text=unicodedata.normalize("NFKC",output).casefold()
    for word in variants:
        word=unicodedata.normalize("NFKC",word).casefold()
        if word.isascii() and re.search(r"(?<![a-z0-9])"+re.escape(word)+r"(?![a-z0-9])",text): return True
        if not word.isascii() and normalize(word) in normalize(text): return True
    return False


def score(plan, results):
    if not plan or len({x["id"] for x in plan})!=len(plan): raise ValueError("need unique benchmark IDs")
    indexed={x["id"]:x for x in results}
    if len(indexed)!=len(results) or set(indexed)!={x["id"] for x in plan}:
        raise ValueError("competitive runs must include each fixture once")
    items=[]
    for fixture in plan:
        r=indexed[fixture["id"]]
        text=r.get("transcript","")
        if not isinstance(text,str) or r.get("status") not in ("completed","unsupported","failed"):
            raise ValueError("status or transcript invalid")
        if r["status"]!="completed":
            items.append(dict(id=r["id"],status=r["status"]))
            continue
        for attr in ("output_matches_intent","ready_to_deliver","audio_ever_uploaded"):
            if type(r.get(attr)) is not bool:
                raise ValueError(f"{r['id']}: human-checked {attr} required")
        seconds=r.get("seconds_to_deliver")
        if r["ready_to_deliver"]:
            if type(seconds) not in (int,float) or not 0<seconds<36000:
                raise ValueError("need time to usable deliverable")
        mandatory=fixture.get("expected_forms",[])
        decoy=fixture.get("never_spoken_forms",[])
        # Never award comparable accuracy to output in the wrong script/language.
        hits=sum(has_form(variants,text) for variants in mandatory) if r["output_matches_intent"] else None
        items.append(dict(id=r["id"],status=r["status"],output_matches_intent=r["output_matches_intent"],
                          eligible_terms=len(mandatory),correct_terms=hits,
                          hallucinated_decoys=sum(has_form(variants,text) for variants in decoy),
                          seconds_to_deliver=seconds if r["ready_to_deliver"] and r["output_matches_intent"] else None,
                          audio_ever_uploaded=r["audio_ever_uploaded"]))
    return items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path);p.add_argument("results",type=Path)
    a=p.parse_args()
    print(json.dumps(score(json.loads(a.plan.read_text()),json.loads(a.results.read_text())),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
