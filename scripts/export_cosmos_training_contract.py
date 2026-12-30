#!/usr/bin/env python3
"""Exact clean100 WAM export + rank32 recipe binding; immutable source, CPU only."""
from pathlib import Path
import argparse,json,os,hashlib
from bimanual_so101.policies import cosmos_recipe as r
from bimanual_so101.factory.adapters import export_cosmos3_wam_manifest,verify_cosmos3_wam_manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--data-profile",choices=("historical","causal12"),default="causal12");x=p.parse_args()
    r.require(os.getenv("CUDA_VISIBLE_DEVICES")=="","CPU-only")
    r.require(not x.out.exists(),"fresh output")
    r.data_preflight(x.dataset,full=True,profile=x.data_profile)
    res=export_cosmos3_wam_manifest(x.dataset,x.out,view_size=(256,256),chunk_size=16,min_idle_streak=18,drop_n_last_frames=65,legacy_clean100_36d_mode=x.data_profile=="historical",allow_seed_pools=("clean100_train",))
    v=verify_cosmos3_wam_manifest(x.out,source_dir=x.dataset);r.require(res["ok"] and v["ok"],"native-independent WAM data contract")
    p0=r.read(x.out/"task_prompt_receipt.json"); conf=r.recipe()
    # Source text stays byte-identical. Historical winner used an explicitly
    # approved single-task replacement in native preprocess, not a rewrite.
    receipt={"status":"CPU_CLEAN100_RANK32_DATA_CONTRACT","data_profile":x.data_profile,"historical_legacy_contract_sha256":r.sha(x.out/"cosmos3_wam_contract.json"),"recipe_sha256":r.sha(r.RECIPE),"source_manifest_sha256":p0["source_manifest_sha256"],"source_prompt_sha256":p0["task_prompt_sha256"],"native_training_prompt_sha256":conf["prompt_sha256_utf8"],"prompt_override":"exact source single-task handover only; do not rewrite data","rank":32,"alpha":64,"applied_updates":32000,"microsteps":64000,"eligible_anchors":76027,"actual_target_draws":255997,"input_keys":["observation.state",*r.CAMERAS],"action":"absolute 12D radians","legacy_aux_not_used_by_model":True,"historical_exact":x.data_profile=="historical","no_native_training_yet":True}
    with (x.out/"cosmos_rank32_training_contract.json").open("x") as f:json.dump(receipt,f,indent=2);f.write("\n")
    print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
