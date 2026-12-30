#!/usr/bin/env python3
"""CPU-only ingestion of completed historical selected ACT locked40, no final score invented.

Requires local original receipts and all selected evidence/checkpoint files, exact caller-provided
hashes, portable manifest revalidation and real bounded evaluator exit. Writes a separate
exclusive sanitized candidate result file; owner/reviewer must review before replacing results.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from bimanual_so101.policies.act_milestone import sha256_file, save_json_exclusive, validate_act_locked40_binding
from bimanual_so101.evaluation.results_schema import validate_result_record

LOCKED=tuple(range(5000,5020))+tuple(range(5100,5120))
ACTUAL_EVALUATOR_SHA="8e36b441ffc9e88977f4966fae916addba57c65c6f31d1bf0151121012f01ebe"
ACTUAL_BOUNDER_SHA="9b12cd072ed9a4d73c6c28d1bc89f784bc3b4b70a28a44ddb89d52a0e4260459"

def req(ok,message):
    if not ok: raise ValueError(message)

def metrics(rows):
    req(tuple(int(r["seed"]) for r in rows)==LOCKED,"exact ordered locked40 denominator")
    req([r["randomized"] for r in rows]==[False]*20+[True]*20,"exact nominal/random split")
    keys=("strict900_crosscheck_passed","strict_passed","real_world_passed","retreat_bonus")
    for r in rows:
        req(all(isinstance(r.get(k),bool) for k in keys),"missing canonical boolean outcome")
        req(not r["retreat_bonus"] or r["real_world_passed"],"retreat without RW")
        req(r["retreat_bonus"]==bool(r["real_world_passed"] and r["rw_stages"].get("retreat_bonus",False)),"canonical RW retreat mismatch")
        req(not r["strict900_crosscheck_passed"] or r["strict_passed"],"strict900 without strict1050")
    flags={"rw_retreat": lambda r:r["real_world_passed"] and r["retreat_bonus"],
           "rw_basket":lambda r:r["real_world_passed"],
           "strict1050":lambda r:r["strict_passed"],
           "strict900":lambda r:r["strict900_crosscheck_passed"]}
    out={}
    for k,fn in flags.items():
        n=sum(bool(fn(r)) for r in rows[:20]);rnd=sum(bool(fn(r)) for r in rows[20:])
        out[k]={"passed":n+rnd,"nominal":n,"random":rnd}
    return out

def failure_counts(rows,strict):
    out=Counter()
    for r in rows:
        if r["strict_passed"] if strict else r["real_world_passed"]: continue
        reason=(r.get("strict_failure") or "timeout") if strict else (r.get("relaxed_failure") or r.get("rw_reason") or "timeout")
        if "torque" in str(reason): key="torque_guard"
        elif "distractor" in str(reason): key="distractor_contact"
        elif reason=="timeout": key="timeout"
        elif "stable_grasp_slip" in str(reason): key="stable_grasp_slip"
        elif "carried_object_env_contact" in str(reason): key="carried_object_env_contact"
        elif "forbidden_contact" in str(reason): key="forbidden_contact"
        else:key="other"
        out[key]+=1
    return {k:out.get(k,0) for k in ("stable_grasp_slip","torque_guard","carried_object_env_contact","distractor_contact","forbidden_contact","timeout","other")}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("receipt","exit-receipt","original-selection","portable-selection","evidence-root","policy-path","pending-record","out"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("receipt-sha","exit-sha"):p.add_argument("--"+k,required=True)
    a=p.parse_args(argv)
    req(not a.out.exists(),"exclusive new candidate output")
    req(sha256_file(a.receipt)==a.receipt_sha and sha256_file(a.exit_receipt)==a.exit_sha,"exact actual external receipt digests")
    record=json.loads(a.pending_record.read_text());sel=record["evaluation"]["multistage_32k_selection_protocol"]
    req(record["status"]=="milestone_32k_selected_locked40_pending" and record["evaluation"]["locked40"] is None,"expected unscored pending result")
    req(sha256_file(a.original_selection)==sel["actual_selector_receipt_sha256"],"historical selection identity")
    original=json.loads(a.original_selection.read_text())
    binding=validate_act_locked40_binding(a.portable_selection,evidence_root=a.evidence_root,policy_path=a.policy_path,expected_selection_sha=sel["portable_manifest_sha256"])
    portable=json.loads(a.portable_selection.read_text())
    req(portable["milestones"]==original["milestones"] and binding["selected_step"]==original["selected_step"]==32000,"portable/historical selection mismatch")
    r=json.loads(a.receipt.read_text());e=json.loads(a.exit_receipt.read_text())
    req(r["schema"]=="act_native_full40_v1" and r["status"]=="completed" and r["total"]==40 and r["cleanup_completed"] is True and r["vram_guard"]["breached"] is False and tuple(r["seed_contract"])==LOCKED,"actual full40 completion/guard")
    req(r["selection_sha"]==sel["actual_selector_receipt_sha256"] and r["checkpoint_receipt_sha"]==binding["selected_checkpoint_sha256"] and r["owner_sha"]==binding["selected_owner_sha256"] and r["runner_sha"]==ACTUAL_EVALUATOR_SHA,"actual selected historical lineage")
    req(e["schema"]=="act_native_eval_bounded_exit_v1" and e["phase"]=="full40" and e["status"]=="pass" and e["exit_code"]==0 and e["cleanup_completed"] is True and e["receipt_sha"]==a.receipt_sha and e["after_vram_mib"]<4096 and e["peak_mib"]<=28672 and e["owner_signal"] is None and e["evaluator_sha"]==r["runner_sha"] and e["owner_sha"]==ACTUAL_BOUNDER_SHA,"actual external EXIT0 and post-idle proof")
    h=r["hello"]
    req(h["policy_type"]=="act" and h["prediction_horizon"]==30 and h["execution_horizon"]==8 and h["batch_execution_horizon"]==8 and h["dtype"]=="float32" and h["n_obs_steps"]==1 and h["inference_micro_batch"]==1 and h["temporal_ensemble_coeff"] is None and h["expected_camera_names"]==["overview","left_wrist","right_wrist"],"exact native frozen ACT H8 HELLO")
    rows=r["results"];m=metrics(rows)
    req(r["primary_rw_retreat_success"]==m["rw_retreat"]["passed"] and r["summary"]["rw_retreat_bonus_success"]==m["rw_retreat"]["passed"] and r["summary"]["rw_success"]==m["rw_basket"]["passed"] and r["summary"]["strict_1050_success"]==m["strict1050"]["passed"] and r["summary"]["strict_900_crosscheck_success"]==m["strict900"]["passed"],"canonical summary vs rows mismatch")
    q=r["summary"];t=record["training"]
    out={"checkpoint_id":"act_032000","label":"ACT 32K (dev4-selected, H8)","checkpoint_receipt_sha256":binding["selected_checkpoint_sha256"],"model_weights_sha256":sha256_file(a.policy_path/"model.safetensors"),"summary_sha256":a.receipt_sha,"external_exit_sha256":a.exit_sha,"total_episodes":40,"execution_horizon":8,"n_obs_steps":1,"flow_seed":0,"flow_replicate":0,"eval_semantics_version":q["eval_semantics_version"],"eval_wall_s":None,"child_total_wall_s":r["wall_s"],"total_wall_s":e["wall_s"],"peak_total_vram_mib":e["peak_mib"],"training_segment":{"cumulative_owner_wall_s":t["all_milestone_owner_wall_s"],"peak_total_train_vram_mib":t["max_measured_total_vram_mib"]},**m,"strict_stages":q["strict_stage_counts"],"rw_stages":q["rw_stage_counts"],"strict_failures":failure_counts(rows,True),"rw_failures":failure_counts(rows,False),"strict_failure_counts_native":q["strict_failure_counts"],"rw_reason_counts_native":q["rw_reason_counts"],"native_guard_failure_count":q["guard_failure_count"],"minor_slip_retained_and_placed":sum(bool(x.get("minor_slip_retained_and_placed",False)) for x in rows),"latency":{"wave_batch_infer_ms_mean":None,"standalone_b1_chunk_ms":None,"standalone_b1_per_action_ms":None,"note":"Actual ACT full40 receipt records total wall, not isolated evaluator wall or wave latency; absent fields not fabricated."},"per_seed":[{k:x.get(k) for k in ("seed","randomized","strict900_crosscheck_passed","strict_passed","real_world_passed","retreat_bonus","strict_stages","rw_stages","strict_failure","relaxed_failure","guard_failure","distractor_contact","rw_reason","control_steps")} for x in rows]}
    record["status"]="verified";record["evaluation"]["locked40"]=[out]
    sel.update(status="selected_locked40_verified",locked40_bound_selection_verified=True,actual_locked40_receipt_sha256=a.receipt_sha,actual_locked40_exit_sha256=a.exit_sha)
    record["evidence_citations"].extend([{"id":"act_32k_locked40_actual","receipt_sha256":a.receipt_sha,"source_role":"actual selected locked40 simulation receipt; raw payload not bundled"},{"id":"act_32k_locked40_actual_exit","receipt_sha256":a.exit_sha,"source_role":"actual bounded EXIT0/post-idle"}])
    errors=validate_result_record(record);req(not errors,"candidate result schema: "+str(errors))
    save_json_exclusive(a.out,record)
    print(json.dumps({"status":"candidate_verified_pending_review","primary_rw_retreat":m["rw_retreat"],"rw_basket":m["rw_basket"],"strict1050":m["strict1050"],"strict900":m["strict900"],"candidate_sha256":sha256_file(a.out)},indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
