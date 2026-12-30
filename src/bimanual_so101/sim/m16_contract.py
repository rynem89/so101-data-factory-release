"""CPU-only M16 port contract. Never launches physics or writes production files."""
import json
import hashlib
from pathlib import Path
import numpy as np

ORDER = ("left_joint_0","left_joint_1","left_joint_2","left_joint_3","left_joint_4","left_gripper_0",
         "right_joint_0","right_joint_1","right_joint_2","right_joint_3","right_joint_4","right_gripper_0")
NATIVE = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper")
CAMERAS = ("overview","left_wrist","right_wrist")
HOME = (0.,-1.58,1.46,1.1,0.,0.)
PHYSICS_HZ = 60
CONTROL_HZ = 20
DECIMATION = 3

def load(path):
    return json.loads(Path(path).read_text())

def reorder_arm(values, source_names, dest_names):
    """Explicit name-based mapping, rejecting missing or duplicate DOFs."""
    source_names, dest_names = tuple(source_names), tuple(dest_names)
    if len(source_names)!=6 or len(set(source_names))!=6 or set(source_names)!=set(NATIVE) or len(dest_names)!=6 or set(dest_names)!=set(NATIVE):
        raise ValueError("invalid native joint order")
    values = np.asarray(values)
    if values.shape[-1:]!=(6,) or not np.isfinite(values).all():
        raise ValueError("invalid joint values")
    return values[..., [source_names.index(name) for name in dest_names]]

def to_native_targets(action, left_names, right_names):
    """Absolute held targets in rad; no normalization/clamping or relative transform."""
    a=np.asarray(action)
    if a.shape[-1:]!=(12,) or not np.isfinite(a).all():
        raise ValueError("M16 action must be 12 finite absolute joint targets")
    return reorder_arm(a[...,:6], NATIVE, left_names), reorder_arm(a[...,6:], NATIVE, right_names)

def from_native_state(left,right,left_names,right_names):
    return np.concatenate((reorder_arm(left,left_names,NATIVE),reorder_arm(right,right_names,NATIVE)),axis=-1)

def camera_entry(preset):
    wxyz=np.asarray(preset["quat_wxyz"], dtype=float)
    xyzw=np.asarray(preset["quat_xyzw"], dtype=float)
    if not np.allclose(wxyz[[1,2,3,0]],xyzw,rtol=0,atol=1e-12) or not np.isclose(np.linalg.norm(xyzw),1):
        raise ValueError("camera quaternion mismatch")
    return {"pos_m":preset["pos_m"],"rot_xyzw":xyzw.tolist(),
            "convention":"ros","focal_length_mm":preset["focal_length_mm"],
            "horizontal_aperture_mm":preset["horizontal_aperture_mm"],
            "vertical_aperture_mm":preset["vertical_aperture_mm"],
            "clipping_range_m":preset["clipping_range"],"resolution_wh":[480,480],"fps":20}

def audit(production, dataset, newton):
    files = {"camera":production/"configs/camera_presets_library.json",
             "home":production/"configs/home_pose_presets.json",
             "dataset":dataset/"meta/info.json",
             "evaluator":production/"src/bimanual_so101.core/benchmark_core.py",
             "folded_evaluator":production/"src/bimanual_so101.core/visual_data/home_poses.py",
             "action":production/"src/bimanual_so101.core/visual_data/action_contract.py",
             "seeds":production/"configs/eval_seeds_lock.json",
             "newton_asset":newton/"assets/so101_camera_newton_ready.usd"}
    camera=load(files["camera"]); home=load(files["home"])["home_pose_presets"]["folded_home_v1"]
    data=load(files["dataset"]); f=data["features"]
    assert data["fps"]==CONTROL_HZ
    for key in ("action","observation.state"):
        assert f[key]["names"]==list(ORDER) and f[key]["shape"]==[12], key
    assert f["observation.state_deployable_36d"]["shape"]==[36]
    assert {x for x in f if x.startswith("observation.images.")} == {"observation.images."+k for k in CAMERAS}
    for k in CAMERAS:
        assert f["observation.images."+k]["shape"]==[480,480,3]
    assert home["q_left_rad"]==list(HOME)==home["q_right_rad"]
    seeds=load(files["seeds"])["pools"]
    old_camera=load(newton/"configs/camera_presets_library.json")
    return {
        "status":"STATIC_CONTRACT_VERIFIED_RUNTIME_NOT_QUALIFIED",
        "scene_profile":"cluttered_room_v1","arm_layout_preset":"tabletop_parallel_v1",
        "overview_preset":"ego_human_torso_v4_right_center","camera_mode":"ego_only",
        "wrist_optics":"wide_bimanual_v2","wrist_housing_tint":"white","contract_preset":"v2_clearance",
        "overview":camera_entry(camera["overview_presets"]["ego_human_torso_v4_right_center"]),
        "wrist":camera["wrist_optics_presets"]["wide_bimanual_v2"],
        "home":home,"cadence":{"physics_hz":60,"control_hz":20,"decimation":3},
        "action":{"representation":"absolute_held_target_rad","order":list(ORDER),
                  "state_shape":[12],"deployable_proprio_shape":[36]},
        "camera_keys":list(CAMERAS),"dataset":{"episodes":data["total_episodes"],"frames":data["total_frames"],"fps":data["fps"]},
        "validation":{"nominal":seeds["val_nominal_20"]["seeds"],"random_seed_pool":seeds["val_random_50"]["seeds"],
                      "strict_max_control_ticks":home["timing_profile"]["strict_max_steps"],
                      "realworld_max_control_ticks":home["timing_profile"]["realworld_max_steps"]},
        "old_newton_gaps":["120 Hz physics/30 Hz policy, not 60/20",
                          "zero home; not folded","4 cameras with overview_ego and overview_exo; not 3",
                          "normalized relative actions; not absolute held targets",
                          "fixed distractor placements; missing randomized M16 room/lighting",
                          "MDP2 reward/success is not independently certified production evaluator",
                          "gripper/robot collisions require pad-level qualification"],
        "old_newton_has_v4_overview":"ego_human_torso_v4_right_center" in old_camera.get("presets",{}),
        "sha256":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()}
    }

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--production",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--newton",type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    print(json.dumps(audit(args.production,args.dataset,args.newton),indent=2))
