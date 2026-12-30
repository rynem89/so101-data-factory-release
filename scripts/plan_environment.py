#!/usr/bin/env python3
"""Inspect a portable SO-101 bimanual environment blueprint; no simulation launch.
Native config-only mode verifies actual Isaac Lab config construction, not physics parity.
"""
import argparse,json,hashlib,os
from pathlib import Path
from dataclasses import asdict
from bimanual_so101.core.paths import CONFIGS_DIR,resolve_robot_usd_path
from bimanual_so101.core.task_contract import build_contract_for_profile,SUPPORTED_ENV_PROFILES,ENV_PROFILE_HYBRID_LEGACY_OVERHEAD
from bimanual_so101.core import geometry as g

def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--environment-profile",choices=SUPPORTED_ENV_PROFILES,default=ENV_PROFILE_HYBRID_LEGACY_OVERHEAD)
    p.add_argument("--robot-usd-path",type=Path);p.add_argument("--num-envs",type=int,choices=(1,4,8,16),default=1)
    p.add_argument("--native-config-check",action="store_true",help="Construct native Isaac Lab config only; requires local USD and simulation Python, CUDA hidden.")
    p.add_argument("--out",type=Path);a=p.parse_args(argv)
    c=build_contract_for_profile(a.environment_profile);c.validate()
    usd=resolve_robot_usd_path(a.robot_usd_path,must_exist=False);asset=json.loads((CONFIGS_DIR/"asset_manifest.json").read_text())["external_local_assets_not_redistributed"][0]
    h=digest(usd) if usd.is_file() else None
    model={"schema":"so101_bimanual_environment_blueprint_v1","status":"cpu_blueprint_only","environment_domain":"simulation","environment_profile":a.environment_profile,"num_envs":a.num_envs,"physics_backend":"ov_physx","renderer":"ovrtx_pathtraced","motor_profile":"ov_physx_fallback","contract":c.as_dict(),"geometry":{"table":asdict(g.TABLE_BOX),"basket":[asdict(x) for x in g.BASKET_BOXES],"cube":{"edge_m":g.CUBE_EDGE_M,"mass_kg":g.CUBE_MASS_KG,"initial_xyz_m":g.CUBE_START_M},"left_base":g.LEFT_BASE_M,"right_base":g.RIGHT_BASE_M,"base_quat_xyzw":g.BASE_QUAT_XYZW},"asset":{"present":usd.is_file(),"sha256":h,"matches_historical_qualified_usd":h==asset["expected_sha256"],"not_bundled":True},"config_sha256":{p.name:digest(p) for p in CONFIGS_DIR.glob("*.json")},"native_config_check":False,"gpu_touched":False,"physical_qualification":False,"benchmark_equivalence_claim":False}
    if a.native_config_check:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="":p.error("--native-config-check requires CUDA_VISIBLE_DEVICES=''")
        if not usd.is_file():p.error("--native-config-check requires user-provided local robot USD")
        from bimanual_so101.sim.newton_runtime import build_m16_closed_loop_scene_cfg
        cfg=build_m16_closed_loop_scene_cfg(physics_backend="ov_physx",renderer_variant="ovrtx_pathtraced",motor_profile_name="ov_physx_fallback",num_envs=a.num_envs,environment_profile=a.environment_profile,robot_usd_path=usd)
        model.update(native_config_check=True,status="native_config_built_not_launched",native_scene_type=type(cfg.scene).__name__,native_sim_type=type(cfg.sim).__name__,native_dt=float(cfg.sim.dt),native_render_interval=int(cfg.sim.render_interval))
    if a.out:
        with a.out.open("x") as f:json.dump(model,f,indent=2);f.write("\n")
    print(json.dumps(model,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
