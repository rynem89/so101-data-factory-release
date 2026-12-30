#!/usr/bin/env python3
"""Validate a concrete data-factory profile and produce CPU-only argv. Never launch GPU."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = {"schema":"so101_factory_profile_v1","task":"cube_handover_v1","environment_profile":"m16_hybrid_legacy_overhead_v1","physics_backend":"ov_physx","renderer":"ovrtx_pathtraced","resolution_hw":[480,480],"export":"lerobot_v3"}
NUMERIC = {"count_per_category":(1,1000),"seed_base":(0,2**31-4000),"cpu_workers":(1,64),"num_cert_envs":(1,16),"num_render_envs":(1,16),"max_total_vram_mib":(1,28672),"max_idle_vram_mib":(1,4096),"min_admission_ram_gib":(16,256),"hard_min_ram_gib":(8,256),"wall_s":(1,86400)}
CATS = {"cat1_normal","cat2_pickup_corr","cat3_handover_corr","cat4_dual_corr"}
WORKSPACE = {"coverage_20mm_15deg","parity_15mm_10deg"}

def validate(profile):
    if not isinstance(profile,dict) or set(profile)!=set(FIXED)|set(NUMERIC)|{"categories","workspace_mode"}:
        raise ValueError("Unknown/missing profile fields")
    for k,v in FIXED.items():
        if profile[k]!=v: raise ValueError(f"Unqualified {k}: {profile[k]!r}; expected {v!r}")
    for k,(lo,hi) in NUMERIC.items():
        x=profile[k]
        if type(x) is not int or not lo<=x<=hi: raise ValueError(f"Invalid {k}: require integer {lo}..{hi}")
    cats=profile["categories"]
    if not isinstance(cats,list) or not cats or any(type(x)!=str or x not in CATS for x in cats) or len(set(cats))!=len(cats): raise ValueError("Invalid categories")
    if profile["workspace_mode"] not in WORKSPACE: raise ValueError("Invalid workspace")
    if profile["max_idle_vram_mib"]>=profile["max_total_vram_mib"] or profile["hard_min_ram_gib"]>profile["min_admission_ram_gib"]: raise ValueError("Inconsistent budget")
    return profile

def argv(profile):
    p=validate(profile)
    return [sys.executable,"scripts/run_two_stage_factory.py","--mode","plan_only","--environment-profile",p["environment_profile"],"--workspace-mode",p["workspace_mode"],"--categories",*p["categories"],*[z for k in NUMERIC for z in ("--"+k.replace("_","-"),str(p[k]))]]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--profile",type=Path,required=True);a=parser.parse_args()
    raw=a.profile.read_bytes()
    try:
        p=json.loads(raw)
        cmd=argv(p)
        # Existing factory plan-only code validates actual parser/options; no execute flags.
        proc=subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True,timeout=30)
        actual=json.loads(proc.stdout)
        if not (actual["mode"]=="plan_only" and actual["physics_backend"]==p["physics_backend"] and actual["renderer_variant"]==p["renderer"]):
            raise ValueError("Factory plan contract mismatch")
    except (ValueError,TypeError,AssertionError,subprocess.SubprocessError) as e:
        print(json.dumps({"status":"HOLD","reason":str(e),"gpu_touched":False,"physical_qualification":False}));return 4
    print(json.dumps({"status":"cpu_profile_plan_only","profile_sha256":hashlib.sha256(raw).hexdigest(),"gpu_touched":False,"physical_qualification":False,"live_authorized":False,"argv":cmd,"factory_plan":actual},indent=2))
    return 0
if __name__=="__main__":raise SystemExit(main())
