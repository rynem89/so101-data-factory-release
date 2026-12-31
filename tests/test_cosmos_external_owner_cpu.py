"""Synthetic receipt finalizer validation; real harmless owned process groups, no GPU."""
import os,sys,json,importlib.util
from pathlib import Path
import pytest
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D/"scripts"))
spec=importlib.util.spec_from_file_location("portable_cosmos_eval",D/"scripts/eval_cosmos_portable.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture(out,*,pending=True):
    child=out/"child";child.mkdir(parents=True)
    seeds=[962100,962101,962000,962001]
    # Entirely synthetic lifecycle fixture, not model output or a benchmark receipt.
    rows=[{"seed":k,"strict_passed":False,"fixture_only":True} for k in seeds]
    partial={"status":"in_progress","completed_count":4,"total_planned":4,"completed_seeds":seeds,"vram_guard":{"breached":False}}
    plan={"seeds":seeds,"ema_manifest_sha256":"test-ema","qualification_sha256":"test-q","native_source_code":{"source.py":"test-source"},"asset_contract_digest":"test-asset"}
    m.write_new(out/"plan.json",plan);m.write_new(child/"partial_receipt.json",partial)
    (child/"partial_per_seed_records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    v={"external_owner_pending":True,"post_idle_verified":False,"vram_guard":{"breached":False},"per_seed":rows,"cosmos_portable_binding":{k:plan[k] for k in ("ema_manifest_sha256","qualification_sha256","native_source_code")},"dual_asset_contract_digest":plan["asset_contract_digest"],"peak_total_vram_mib":25000}
    if pending:m.write_new(child/"child_completed_pending_owner.json",v)
    g={"status":"pass","exit_code":0,"cleanup_completed":True,"pgid_reaped":True,"post_idle_verified":True,"owner_signal":None,"after_vram_mib":3900,"after_host_ram_gib":40,"peak_vram_mib":25200,"min_host_ram_gib":30,"wall_s":550}
    return plan,g

def test_synthetic_finalizer_requires_clean_owner_fields(tmp_path):
    p,g=fixture(tmp_path/"positive");assert m.finalize_owner(tmp_path/"positive",p,g)==0
    s=m.r.read(tmp_path/"positive/eval_seeds_summary.json");assert s["post_idle_verified"] and not s["external_owner_pending"] and len(s["per_seed"])==4
    for k,v in [("exit_code",1),("cleanup_completed",False),("pgid_reaped",False),("after_vram_mib",4096),("peak_vram_mib",28673),("min_host_ram_gib",5)]:
        o=tmp_path/k;p,g=fixture(o);g[k]=v;assert m.finalize_owner(o,p,g)==4 and not (o/"eval_seeds_summary.json").exists()

def test_partial_only_never_promoted(tmp_path):
    p,g=fixture(tmp_path/"partial",pending=False);assert m.finalize_owner(tmp_path/"partial",p,g)==4
    assert not (tmp_path/"partial/eval_seeds_summary.json").exists()

def test_changed_or_malformed_rows_hold(tmp_path):
    for i in range(4):
        o=tmp_path/str(i);p,g=fixture(o);child=o/"child";f=child/"child_completed_pending_owner.json"
        if i==0:f.write_text("{bad")
        elif i==1:
            x=json.loads(f.read_text());x["per_seed"].pop();f.write_text(json.dumps(x))
        elif i==2:
            x=json.loads(f.read_text());x["cosmos_portable_binding"]["ema_manifest_sha256"]="wrong";f.write_text(json.dumps(x))
        else:
            x=json.loads(f.read_text());x["cosmos_portable_binding"]["native_source_code"]={"wrong":"source"};f.write_text(json.dumps(x))
        assert m.finalize_owner(o,p,g)==4 and not (o/"eval_seeds_summary.json").exists()

def test_real_harmless_owned_process_group(tmp_path):
    from bimanual_so101.sim.gpu_guard import run_owned_gpu_subprocess
    lock=tmp_path/"owner.lock";log=tmp_path/"child.log"
    code="""import sys,os
from bimanual_so101.evaluation import runner_v4_1 as r
r.require_cosmos_external_owner(sys.argv[1])
r.verify_policywire_endpoint=lambda *a,**kw:{'cpu_test':True}
with r.cosmos_external_group_server([sys.executable,'-c','import time;time.sleep(10)'],host='127.0.0.1',port=5557,ready_timeout_s=1,expected_policy_type='cpu') as (p,_):
 if os.name != 'nt':
  assert os.getpgid(p.pid)==os.getpgrp()
 else:
  assert p.pid != os.getpid()
assert p.poll() is not None
print('CPU child server same PGID and reaped')
"""
    g=run_owned_gpu_subprocess([sys.executable,"-c",code,str(lock)],lock_path=lock,wall_s=10,cap_vram_mib=28672,max_idle_vram_mib=4096,min_admission_ram_gib=16,hard_min_ram_gib=6,owner_pid_env_key="COSMOS_DEV4_OWNER_PID",vram_fn=lambda:3900,ram_fn=lambda:40,device="cpu",check_conflicts=False,require_offline=False,log_path=log)
    assert g["status"]=="pass" and g["pgid_reaped"] and g["post_idle_verified"] and "same PGID and reaped" in log.read_text()
