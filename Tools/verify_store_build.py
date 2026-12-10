#!/usr/bin/env python3
"""Fail-closed local check for the v1.0 build shape. Does not contact App Store Connect."""
import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import re
import subprocess
from package_embedded_model import measure


WATCH_FILES=("FlashFront.mlmodelc","FlashWatch.mlmodelc","FlashVocabulary.json","FlashWatchManifest.json","Flash-LICENSE.txt",
             "Flash-NOTICE.txt","FlashLM.bin","FlashLMManifest.json")
WATCH_SINCE_BUILD=18
# Both apps are written in Traditional Chinese. Without the zh-Hant region iOS falls back to English
# for system text (Cancel, share sheet) and dates ("Dec 7, 2026") inside Chinese screens.
LOCALIZED_SINCE_BUILD=18


def localized(bundle, data):
    return data.get("CFBundleDevelopmentRegion")=="zh-Hant" and (bundle/"zh-Hant.lproj").is_dir()


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()


def verify_watch(app, phone, check_signature=True, required=False, accept_untuned=False):
    """The embedded Apple Watch app: same version, companion of this App, CTC + tuned release 3-gram LM."""
    apps=sorted((app/"Watch").glob("*.app")) if (app/"Watch").is_dir() else []
    if not apps:
        if required: raise ValueError("Apple Watch app missing from this build")
        return None
    if len(apps)!=1: raise ValueError("expected a single embedded Apple Watch app")
    w=apps[0]
    data=plistlib.loads((w/"Info.plist").read_bytes())
    if (data.get("CFBundleShortVersionString")!=phone["CFBundleShortVersionString"]
            or data.get("CFBundleVersion")!=phone["CFBundleVersion"]):
        raise ValueError("Apple Watch and iPhone version/build disagree")
    if (data.get("CFBundleIdentifier")!=phone["CFBundleIdentifier"]+".watchkitapp"
            or data.get("WKCompanionAppBundleIdentifier")!=phone["CFBundleIdentifier"] or data.get("WKApplication") is not True):
        raise ValueError("Apple Watch app is not this App's companion")
    if not localized(w,data):
        raise ValueError("Apple Watch app is not localized as zh-Hant")
    if not data.get("NSMicrophoneUsageDescription") or "NSSpeechRecognitionUsageDescription" in data:
        raise ValueError("invalid Apple Watch privacy purpose strings")
    sdk=re.match(r"watchos(\d+)",data.get("DTSDKName",""))
    phone_sdk=re.match(r"iphoneos(\d+)",phone.get("DTSDKName",""))
    if not sdk or not phone_sdk or sdk[1]!=phone_sdk[1]:
        raise ValueError("build the Apple Watch app with the same Xcode SDK as the iPhone App")
    m=plistlib.loads((w/"PrivacyInfo.xcprivacy").read_bytes())
    if m.get("NSPrivacyTracking") or m.get("NSPrivacyTrackingDomains") or m.get("NSPrivacyCollectedDataTypes"):
        raise ValueError("unexpected Apple Watch tracking/data declaration")
    for name in WATCH_FILES:
        if not (w/name).exists(): raise ValueError(f"Apple Watch artifact {name} missing")
    if (w/"TEST-ONLY").exists(): raise ValueError("Apple Watch app carries fixture weights")
    flash=json.loads((w/"FlashWatchManifest.json").read_text())
    lm=json.loads((w/"FlashLMManifest.json").read_text())
    # Build 19 on: the streaming export (640 ms steps, encoder on the Neural Engine) replaces the 10.24 s window.
    if (flash.get("testOnly") is not False or flash.get("format")!="flash-stream/1" or flash.get("sampleRate")!=24000
            or flash.get("chunkSamples")!=15360 or not float(flash.get("neuralEngineShare") or 0)>=0.95
            or not int(flash.get("topK") or 0)>0
            or not any(c.get("speech") is True and c.get("sameText") is True for c in flash.get("checks",[]))):
        raise ValueError("Apple Watch Flash model is not a verified release export")
    if (lm.get("format")!="BBLM/1" or lm.get("order")!=3 or lm.get("testOnly") is not False
            or (lm.get("tuned") is not True and not accept_untuned)
            or lm.get("lmSHA256")!=sha256(w/"FlashLM.bin")):
        raise ValueError("Apple Watch 3-gram LM is not a tuned release build")
    if not flash.get("tokenizerSHA256") or flash.get("tokenizerSHA256")!=lm.get("tokenizerSHA256"):
        raise ValueError("Apple Watch LM and Flash model use different tokenizers")
    if not (w/"Flash-LICENSE.txt").stat().st_size or not (w/"Flash-NOTICE.txt").stat().st_size:
        raise ValueError("empty Flash LICENSE/NOTICE")
    if check_signature:
        libraries=subprocess.check_output(["otool","-L",str(w/data["CFBundleExecutable"])],text=True)
        if "Speech.framework/" in libraries: raise ValueError("Apple Speech dependency in Apple Watch app")
    return {"bundle":data["CFBundleIdentifier"],"sdk":data["DTSDKName"],"lm_alpha":lm.get("alpha"),"lm_beta":lm.get("beta"),"lm_tuned":lm.get("tuned") is True,
            "watch_bytes":sum(f.stat().st_size for f in w.rglob("*") if f.is_file())}


def verify(archive, model_budget=1_500_000_000, check_signature=True, expected_build=None, require_watch=None,
           accept_untuned=False):
    matches=list((archive/"Products/Applications").glob("*.app"))
    if len(matches)!=1:
        raise ValueError("expected a single archived App")
    app=matches[0]
    data=plistlib.loads((app/"Info.plist").read_bytes())
    m=plistlib.loads((app/"PrivacyInfo.xcprivacy").read_bytes())
    build=data.get("CFBundleVersion","")
    if (data.get("CFBundleShortVersionString")!="1.0.0" or not re.fullmatch(r"[1-9][0-9]*",build)
            or expected_build is not None and build!=str(expected_build)):
        raise ValueError("unexpected App version/build")
    metadata=plistlib.loads((archive/"Info.plist").read_bytes())["ApplicationProperties"]
    if metadata.get("CFBundleVersion")!=build:
        raise ValueError("archive and app build numbers disagree")
    if data.get("UIDeviceFamily")!=[1] or "iphone-performance-gaming-tier" not in data.get("UIRequiredDeviceCapabilities",[]):
        raise ValueError("release device limit did not survive Xcode")
    if not data.get("NSMicrophoneUsageDescription") or "NSSpeechRecognitionUsageDescription" in data:
        raise ValueError("invalid privacy purpose strings")
    if int(build)>=LOCALIZED_SINCE_BUILD and not localized(app,data):
        raise ValueError("App is not localized as zh-Hant")
    if int(build)>=11 and not data.get("NSCameraUsageDescription"):
        raise ValueError("camera purpose string missing")
    if int(build)>=14 and data.get("UIBackgroundModes") != ["audio"]:
        raise ValueError("expected audio-only background mode")
    for name in ("LICENSE","NOTICE"):
        if not (app/"BlackBearNative"/name).is_file():
            raise ValueError(f"embedded model {name} missing")
    sdk=re.match(r"iphoneos(\d+)",data.get("DTSDKName",""))
    if not sdk or int(sdk[1])<27:
        raise ValueError("use the iOS 27 SDK for this build")
    if m["NSPrivacyTracking"] or m["NSPrivacyTrackingDomains"] or m["NSPrivacyCollectedDataTypes"]:
        raise ValueError("unexpected tracking/data declaration")
    watch=verify_watch(app,data,check_signature,
                       int(build)>=WATCH_SINCE_BUILD if require_watch is None else require_watch,accept_untuned)
    sizes=measure(archive)
    if not sizes["distribution_ready"]: raise ValueError("unqualified model")
    if sizes["model_bytes"]>model_budget: raise ValueError("model is over the requested size budget")
    if check_signature:
        subprocess.run(["codesign","--verify","--deep","--strict",str(app)],check=True)
        libraries=subprocess.check_output(["otool","-L",str(app/data["CFBundleExecutable"])],text=True)
        if "Speech.framework/" in libraries: raise ValueError("Apple Speech dependency in app")
    return {"version":data["CFBundleShortVersionString"],"build":build,"sdk":data["DTSDKName"],**sizes,"watch":watch,
            "note":"Local archive shape only; not an Apple validation, TestFlight or physical device result."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--model-budget",type=int,default=1_500_000_000)
    p.add_argument("--build-number",type=int,help="require the exact expected CFBundleVersion")
    p.add_argument("--phone-only",action="store_true",help=f"allow a build {WATCH_SINCE_BUILD}+ without the Apple Watch app")
    p.add_argument("--accept-untuned-lm",action="store_true",help="allow the watch LM's development alpha/beta (explicit release decision)")
    a=p.parse_args()
    print(json.dumps(verify(a.archive,a.model_budget,expected_build=a.build_number,
                            require_watch=False if a.phone_only else None,accept_untuned=a.accept_untuned_lm),ensure_ascii=False,indent=2))
