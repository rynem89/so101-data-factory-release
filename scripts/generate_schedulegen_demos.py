#!/usr/bin/env python3
"""CPU-only ScheduleGen expert planning; actual local parallel factory planner.
Plans are not certified demos until the separate guarded physical Stage 1 passes.
"""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from bimanual_so101.schedulegen.bridge import SCHEDULEGEN_CATEGORIES
from bimanual_so101.data.batched_factory import WORKSPACE_MODES,plan_schedulegen_cases_parallel
from bimanual_so101.core.task_contract import ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
from bimanual_so101.factory.contracts import check_seed_pool_conflicts

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--categories",nargs="+",choices=SCHEDULEGEN_CATEGORIES,default=list(SCHEDULEGEN_CATEGORIES))
    p.add_argument("--count-per-category",type=int,default=1)
    p.add_argument("--seed-base",type=int,default=990000)
    p.add_argument("--allow-clean100-repro",action="store_true",default=False)
    p.add_argument("--cpu-workers",type=int,default=2)
    p.add_argument("--workspace-mode",choices=tuple(sorted(WORKSPACE_MODES)),default="coverage_20mm_15deg")
    p.add_argument("--environment-profile",choices=(ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,),default=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD,help="Only validated tabletop-parallel planner geometry; other layouts require requalification.")
    p.add_argument("--source-parquets",nargs=1,type=Path,default=None,help="One explicit compatible local action parquet; otherwise built-in synthetic templates.")
    p.add_argument("--save-dir",type=Path,help="Fresh local directory for planned target NPZ files; no writes if omitted.")
    p.add_argument("--output-json",type=Path,help="Exclusive local planning summary.")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(argv)
    if a.cpu_workers<1 or not 1<=a.count_per_category<=1000 or a.seed_base<0 or len(set(a.categories))!=len(a.categories):p.error("positive worker/count (max1000), nonnegative seed, unique categories required")
    source=a.source_parquets[0] if a.source_parquets else Path(os.environ["SO101_SEED_PARQUET"]) if os.environ.get("SO101_SEED_PARQUET") else None
    if source is not None and (not source.is_file() or source.suffix!=".parquet"):p.error("explicit local .parquet source missing/invalid")
    if a.save_dir is not None and a.save_dir.exists():p.error("--save-dir must be fresh, never overwrite")
    if a.output_json is not None and a.output_json.exists():p.error("--output-json must be fresh, never overwrite")
    seed_map={cat:[a.seed_base+ci*1000+k for k in range(a.count_per_category)] for ci,cat in enumerate(a.categories)}
    all_seeds=[s for sl in seed_map.values() for s in sl]
    seed_purpose="clean100_repro" if a.allow_clean100_repro else "fresh_generation"
    seed_check=check_seed_pool_conflicts(all_seeds,purpose=seed_purpose)
    if not seed_check["ok"]:
        raise SystemExit(f"Fresh generation refuses reserved/protected seeds ({seed_purpose}): {seed_check['conflicts']}. Use a fresh unused --seed-base (or --allow-clean100-repro strictly for clean100).")
    plan={"mode":"dry_run" if a.dry_run else "cpu_plan","categories":list(a.categories),"category_seeds":seed_map,"count_per_category":a.count_per_category,"seed_base":a.seed_base,"seed_check":seed_check,"cpu_workers":a.cpu_workers,"workspace_mode":a.workspace_mode,"environment_profile":a.environment_profile,"skill_source":"explicit_local_parquet" if source else "built_in_synthetic_templates","save_target_npz":a.save_dir is not None,"remote_workers_supported":False,"physical_certification":False,"gpu_touched":False}
    if a.dry_run:print(json.dumps(plan,indent=2));return 0
    result=plan_schedulegen_cases_parallel(seed_map,workspace_mode=a.workspace_mode,max_workers=a.cpu_workers,save_dir=a.save_dir,source_parquet=source)
    result.update(plan)
    if a.output_json is not None:
        a.output_json.parent.mkdir(parents=True,exist_ok=True)
        with a.output_json.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps(result,indent=2))
    return 0 if result.get("ok") else 1
if __name__=="__main__":raise SystemExit(main())
