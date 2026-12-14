"""Provisional Phase 10B readiness checks; never auto-approve visual quality.

Thresholds are conservative engineering targets for our VERA demo. They are
not requirements claimed by the FacePlex authors. Missing evidence fails closed.
"""

import json
from pathlib import Path

from ..full_training.data import ROOT


def read(name):
    path=ROOT/"quality-repair"/name
    return json.loads(path.read_text()) if path.exists() else None


def readiness():
    checks=[]
    def require(name, value, condition, target, source):
        status = "not_measured" if value is None else ("pass" if condition(value) else "fail")
        checks.append(dict(name=name,status=status,measured=value,target=target,source=source))

    val=read("viseme-validation.json")
    best=val.get("selected",{}).get("metrics",{}) if val else {}
    require("FLAME validated opening recall",best.get("opening_recall"),lambda x:x>=.75,
            ">=75%", "fresh VOCASET validation")
    require("FLAME false opening on near-closed",best.get("false_open_rate"),lambda x:x<=.10,
            "<=10%", "fresh VOCASET validation")
    require("FLAME closure recall",best.get("closure_recall"),lambda x:x>=.8,
            ">=80%", "fresh VOCASET validation")

    physical=read("viseme-physical-config.json")
    selection=(physical.get("selected") if physical else None)
    pm=physical.get("options",{}).get("temporal-"+selection,{}) if selection else {}
    require("Physical Kian opening recall",pm.get("opening_recall"),lambda x:x>=.7,
            ">=70%", "stock Kian validation")
    require("Physical Kian false open",pm.get("false_open_rate"),lambda x:x<=.1,
            "<=10%", "stock Kian validation")
    require("Physical Kian closure recall",pm.get("closure_recall"),lambda x:x>=.75,
            ">=75%", "stock Kian validation")
    require("Physical Kian release recall",pm.get("release_hits")/max(pm.get("release_count",1),1)
            if pm else None,lambda x:x>=.60,">=60%", "stock Kian validation")

    locked=read("viseme-locked-evaluation.json")
    audit=(locked.get("audit",{}).get("kian",{}).get("temporal-locked",{}) if locked else {})
    require("Fresh-audit physical opening recall",audit.get("opening_recall"),lambda x:x>=.70,
            ">=70%", "separate held-out VOCASET audit")
    require("Fresh-audit false physical openings",audit.get("false_open_rate"),lambda x:x<=.10,
            "<=10%", "separate held-out VOCASET audit")
    require("Fresh-audit physical release recall",
            audit.get("release_hits")/max(audit.get("release_count",1),1) if audit else None,
            lambda x:x>=.60,">=60%", "separate held-out VOCASET audit")

    unseen=read("viseme-review.json")
    u=unseen.get("unseen",{}).get("temporal",{}) if unseen else {}
    flame_median=u.get("flame",{}).get("own_median")
    kian_median=u.get("kian",{}).get("own_median")
    require("Unseen speech opening retained in Kian",
            kian_median/flame_median if flame_median and kian_median is not None else None,
            lambda x:x>=.7,">=70% of FLAME own-active median gap",
            "unseen prerecorded conversation, FLAME vs Kian")

    state=read("state-test.json")
    source=state.get("by_source",{}) if state else {}
    for name,score in (("real",.85),("semreact",.90)):
        selected=source.get(name,{}).get("detected",{})
        require(name+" speaking-state F1",selected.get("f1"),lambda x,r=score:x>=r,
                f">={score:.0%}", "separate audio test")

    router=json.loads((ROOT/"run/test.json").read_text()) if (ROOT/"run/test.json").exists() else None
    events=router["router"]["v3"] if router else {}
    require("Automatic reaction F1",events.get("f1"),lambda x:x>=.6,
            ">=60%", "existing event test")
    require("Automatic reaction recall",events.get("recall"),lambda x:x>=.6,
            ">=60%", "existing event test")
    require("Automatic idle false reactions",events.get("idle_false_rate"),lambda x:x<=.1,
            "<=10%", "existing event test")

    head=read("head-comparison.json")
    if head:
        new=head["stabilized"]
        old=head["original"]
        require("Head jerk 95th percentile",new.get("p95_head_jerk_deg"),lambda x:x<=1,
                "<=1 deg", "held-out video")
        extent=(new["head_extent_deg"]/old["head_extent_deg"] if old["head_extent_deg"] else 0.)
        require("Head gesture extent retained",extent,lambda x:x>=.8,
                ">=80% of V3", "held-out video")
    else:
        require("Head jerk 95th percentile",None,lambda x:False,"<=1 deg","held-out video")

    for name in ("Natural blink without visible eye artifacts", "Phoneme closure and release", "Full video human visual review", "Diverse natural facial emotions", "Realistic listener gestures"):
        require(name,None,lambda x:False,"independently verified", "manual visual or new labeled evidence")

    return dict(phase11_ready=all(c["status"]=="pass" for c in checks),
                pass_count=sum(c["status"]=="pass" for c in checks),
                failure_count=sum(c["status"]=="fail" for c in checks),
                unmeasured_count=sum(c["status"]=="not_measured" for c in checks),
                checks=checks,
                note="These engineering targets were defined to expose unresolved problems, not a FacePlex paper benchmark. Even all green numeric checks cannot certify natural facial behavior. Remain in Phase 10B until visual acceptance.")


if __name__=="__main__":
    print(json.dumps(readiness(),indent=2))
