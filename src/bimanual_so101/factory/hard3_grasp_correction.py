"""Opt-in measured-grasp correction of the existing concurrent three-cube task.
Pinned SimScale MIT source math; no datasets, weights, native assets or private files bundled.
"""
from dataclasses import dataclass
from typing import Literal
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from .mimic_retarget import _T_USD_TO_SG,_validate_se3
@dataclass(frozen=True)
class SourceGraspReference:
    """Reference grasp pose and remaining carried-object EEF path."""

    source_demo_id: str
    source_sha256: str
    frame_convention: str
    arm_side: Literal["left", "right"]
    src_eef_pose_se3: np.ndarray
    src_obj_pose_se3: np.ndarray
    remaining_eef_poses_se3: np.ndarray  # (K, 4, 4)
    remaining_jaw_rad: np.ndarray  # (K,)
    old_tape_sha256: str = ""
    source_boundary_tick: int = 0

    def validate(self) -> None:
        if not self.source_demo_id or not self.source_sha256:
            raise ValueError("SourceGraspReference requires non-empty source_demo_id and source_sha256")
        if self.frame_convention != "sg_world_si_m_se3":
            raise ValueError(f"Source frame_convention must be 'sg_world_si_m_se3', got {self.frame_convention!r}")
        if self.arm_side not in ("left", "right"):
            raise ValueError(f"Invalid source arm_side={self.arm_side!r}")
        _validate_se3(self.src_eef_pose_se3, "src_eef_pose_se3")
        _validate_se3(self.src_obj_pose_se3, "src_obj_pose_se3")
        rem = np.asarray(self.remaining_eef_poses_se3, dtype=np.float64)
        jaw = np.asarray(self.remaining_jaw_rad, dtype=np.float64)
        if rem.ndim != 3 or rem.shape[1:] != (4, 4) or rem.shape[0] < 2 or not np.isfinite(rem).all():
            raise ValueError(f"remaining_eef_poses_se3 must be finite (>=2, 4, 4), got {rem.shape}")
        if jaw.shape != (rem.shape[0],) or not np.isfinite(jaw).all():
            raise ValueError(f"remaining_jaw_rad must have shape ({rem.shape[0]},) and be finite")

def _obj_pose_usd_xyzw_to_sg_se3(pos_xyz: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    t_usd = np.eye(4, dtype=np.float64)
    q = np.asarray(quat_xyzw, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(float(np.linalg.norm(q)) - 1.0) > 1e-3:
        raise ValueError(f"Invalid object quaternion xyzw: norm={float(np.linalg.norm(q)):.6f}")
    t_usd[:3, :3] = Rotation.from_quat(q).as_matrix()
    t_usd[:3, 3] = np.asarray(pos_xyz, dtype=np.float64)
    return _T_USD_TO_SG @ t_usd

def compute_tape_sha256(tape_12d: np.ndarray) -> str:
    """Canonical SHA-256 digest of a finite ``(>=2, 12)`` float64 joint tape."""
    arr = np.asarray(tape_12d)
    if arr.ndim != 2 or arr.shape[1] != 12 or arr.shape[0] < 2:
        raise ValueError(f"Tape must have shape (>=2, 12), got {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Tape must be numeric, got dtype {arr.dtype}")
    arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(arr_f64).all():
        raise ValueError("Tape contains non-finite values")
    return hashlib.sha256(arr_f64.tobytes()).hexdigest()

@dataclass(frozen=True)
class CarryEventSpec:
    event: str
    object_name: str
    arm: int
    evaluator_flag: str
    forbidden_flag: str | None = None

def capture_rigid_event(spec, frame, evaluator, *, tick, task_id, lane_id):
    if not evaluator.reset_verified or evaluator.failure is not None:
        return None
    if not evaluator.flags.get(spec.evaluator_flag, False):
        return None
    if spec.forbidden_flag and evaluator.flags.get(spec.forbidden_flag, False):
        return None
    state = np.asarray(frame.objects[spec.object_name], dtype=np.float64)
    pads = np.asarray(frame.object_pad_forces[spec.object_name], dtype=np.float64)
    q = np.asarray(frame.q, dtype=np.float64).reshape(12)
    qd = np.asarray(frame.qd, dtype=np.float64).reshape(12)
    target = np.asarray(frame.target, dtype=np.float64).reshape(12)
    contact = float(evaluator.spec.contact_N)
    min_z = float(evaluator.spec.lift_min_z_m)
    if (state.shape != (13,) or pads.shape != (2,2)
        or not all(np.isfinite(x).all() for x in (state,pads,q,qd,target))
        or not np.isfinite(frame.t_s) or not np.isfinite(contact) or contact <= 0
        or not np.isfinite(min_z) or min_z <= 0):
        raise ValueError("invalid measured rigid carry event")
    if (state[2] < min_z or np.min(pads[spec.arm]) < contact
        or np.max(pads[1-spec.arm]) >= contact):
        return None
    return dict(event=spec.event,object_name=spec.object_name,arm=spec.arm,
        task_id=str(task_id),lane_id=str(lane_id),tick=int(tick),t_s=float(frame.t_s),
        q=q.copy(),qd=qd.copy(),held_target=target.copy(),object_wxyz=state.copy(),
        pads=pads.copy(),contact_n=contact,min_z_m=min_z,
        flags=np.array([evaluator.reset_verified,evaluator.failure is None,
                   evaluator.flags[spec.evaluator_flag]],dtype=np.bool_))

def event_npz_fields(events):
    """Native measured snapshots, no Python pickle and no guessed pad values."""
    return {f"rigid_carry_{event}_{key}": np.asarray(value)
            for event, values in events.items() for key,value in values.items()}

def source_event_status(task_id, events):
    required={x.event for x in TASK_EVENTS[task_id]}
    missing=sorted(required-set(events))
    return {"status":"source_events_captured" if not missing else "source_events_missing",
            "captured_events":sorted(events),"missing_events":missing}

def load_rigid_event_reference(path, expected_sha, task_id, es):
    """Read actual captured event only, with synchronized next pre-step proof."""
    import hashlib
    from pathlib import Path
    from bimanual_so101.schedulegen.kinematics import forward_kinematics
    p=Path(path); actual=hashlib.sha256(p.read_bytes()).hexdigest()
    if not expected_sha or actual!=expected_sha:
        raise ValueError("Rigid source SHA mismatch")
    prefix=f"rigid_carry_{es.event}_"
    with np.load(p,allow_pickle=False) as f:
        e={k[len(prefix):]: f[k] for k in f.files if k.startswith(prefix)}
        required={"event","object_name","arm","task_id","lane_id","tick","t_s","q","qd","held_target","object_wxyz","pads","contact_n","min_z_m","flags"}
        if set(e)!=required:
            raise ValueError("Missing actual rigid source event fields")
        if str(e["task_id"])!=task_id or str(e["event"])!=es.event or str(e["object_name"])!=es.object_name or int(e["arm"])!=es.arm:
            raise ValueError("Rigid source event identity mismatch")
        q=np.asarray(e["q"],dtype=np.float64); qd=np.asarray(e["qd"],dtype=np.float64)
        obj=np.asarray(e["object_wxyz"],dtype=np.float64); pads=np.asarray(e["pads"])
        tick=int(e["tick"]); t=float(e["t_s"]); cn=float(e["contact_n"]); min_z=float(e["min_z_m"])
        names=list(f["object_names"]); ix=names.index(es.object_name)
        if (q.shape!=(12,) or qd.shape!=(12,) or obj.shape!=(13,) or pads.shape!=(2,2)
            or not all(np.isfinite(a).all() for a in (q,qd,obj,pads)) or not np.isfinite([t,cn,min_z]).all()
            or cn<=0 or min_z<=0 or obj[2]<min_z or np.min(pads[es.arm])<cn or np.max(pads[1-es.arm])>=cn
            or not np.array_equal(e["flags"],[True,True,True]) or tick<1 or tick>=len(f["q_20hz"])-1
            or int(f["control_tick_ids"][tick])!=tick or abs(float(f["timestamps"][tick])-t)>1e-4
            or np.max(np.abs(f["q_20hz"][tick]-q))>1e-6 or np.max(np.abs(f["qd_20hz"][tick]-qd))>1e-6
            or np.max(np.abs(f["objects_20hz_xyzw"][tick,ix]-np.r_[obj[:3],np.roll(obj[3:7],-1),obj[7:]]))>1e-6):
            raise ValueError("Rigid source actual event failed synchronization/physical eligibility")
        rem=np.vstack([q,np.asarray(f["q_20hz"][tick:],dtype=np.float64)])
    arm=("left","right")[es.arm]; j=5+6*es.arm; sl=slice(j-5,j)
    seq=np.stack([forward_kinematics(row[sl],arm).T_tcp for row in rem])
    return SourceGraspReference(p.name,actual,"sg_world_si_m_se3",arm,seq[0],
        _obj_pose_usd_xyzw_to_sg_se3(obj[:3],np.roll(obj[3:7],-1)),seq,rem[:,j],
        old_tape_sha256=compute_tape_sha256(rem),source_boundary_tick=tick)

def hard3_measured_relation(event,es,ref,expected_source_sha):
    """Use actual grasp relation in existing full concurrent destination planner."""
    from bimanual_so101.schedulegen.kinematics import forward_kinematics
    from .mimic_retarget import compute_live_grasp_correction
    if es.event not in HARD3_CORRECTION_EVENTS or str(event["event"])!=es.event:
        raise ValueError("Hard3 exact destination replan event required")
    arm=("left","right")[es.arm];j=5+6*es.arm
    q=np.asarray(event["q"],dtype=np.float64)
    obj=np.asarray(event["object_wxyz"],dtype=np.float64)
    ee=forward_kinematics(q[j-5:j],arm).T_tcp
    pose=_obj_pose_usd_xyzw_to_sg_se3(obj[:3],np.roll(obj[3:7],-1))
    c=compute_live_grasp_correction(ref.src_eef_pose_se3,ref.src_obj_pose_se3,pose,ee,
          arm_side=arm,expected_arm_side=ref.arm_side,source_digest=ref.source_sha256,
          expected_source_digest=expected_source_sha,max_trans_m=.015,max_rot_deg=10.,pose_age_s=0.)
    relation=np.linalg.inv(ee)@pose
    info={"event":es.event,"object_name":es.object_name,"arm":arm,"source_sha256":ref.source_sha256,
          "source_boundary_tick":ref.source_boundary_tick,"boundary_tick":int(event["tick"]),
          "correction_trans_mm":1000*c.trans_err_m,"correction_rot_deg":c.rot_err_deg,
          "measured_live_rel_tcp_to_cube":relation.tolist(),
          "simscale_commit":"5b9bdd7aa4435de6e8d6eacaaad628f9c7420e52",
          "mode":"measured_relation_in_original_concurrent_replanner"}
    return relation,info

def verify_hard3_boundary_corrections(path,actual_sha,record):
    """Independently rederive both actual source/live SE3 relations and check hashed phase lineage."""
    from .mimic_retarget import compute_live_grasp_correction
    receipts=record.get("rigid_carry_corrections",{})
    with np.load(path,allow_pickle=False) as f:
        marked="hard3_measured_correction_mode" in f.files
        if not marked:
            if receipts: raise ValueError("Hard3 correction receipts without native marked tape")
            return True
        if str(f["hard3_measured_correction_mode"])!="measured_relation_in_original_concurrent_replanner":
            raise ValueError("Unknown hard3 correction mode")
    if set(receipts)!=set(HARD3_CORRECTION_EVENTS) or record.get("rigid_carry_corrected_diagnostic_passed") is not True:
        raise ValueError("Hard3 requires both applied actual native replan corrections")
    for name,phase,bt_key in zip(HARD3_CORRECTION_EVENTS,("phase2","phase3"),("replan1_boundary_tick","replan2_boundary_tick")):
        es=next(x for x in TASK_EVENTS["cooperative_stack_bimanual_v1"] if x.event==name)
        info=receipts[name];sha=info["source_sha256"]
        src=load_rigid_event_reference(info["source_path"],sha,"cooperative_stack_bimanual_v1",es)
        live=load_rigid_event_reference(path,actual_sha,"cooperative_stack_bimanual_v1",es)
        arm=src.arm_side
        c=compute_live_grasp_correction(src.src_eef_pose_se3,src.src_obj_pose_se3,live.src_obj_pose_se3,live.src_eef_pose_se3,
            arm_side=arm,expected_arm_side=live.arm_side,source_digest=sha,expected_source_digest=src.source_sha256,
            max_trans_m=.015,max_rot_deg=10.,pose_age_s=0.)
        rel=np.linalg.inv(live.src_eef_pose_se3)@live.src_obj_pose_se3
        if (str(info["event"])!=name or str(info["object_name"])!=es.object_name
            or info["boundary_tick"]!=live.source_boundary_tick or info["boundary_tick"]!=record[bt_key]
            or info["source_boundary_tick"]!=src.source_boundary_tick or info["phase_motion_sha256"]!=record[f"{phase}_motion_sha256"]
            or abs(1000*c.trans_err_m-float(info["correction_trans_mm"]))>1e-7
            or abs(c.rot_err_deg-float(info["correction_rot_deg"]))>1e-7
            or not np.allclose(rel,np.asarray(info["measured_live_rel_tcp_to_cube"]),atol=1e-9,rtol=0)):
            raise ValueError(f"Hard3 actual grasp relation/phase provenance mismatch {name}")
    return True

TASK_EVENTS={"cooperative_stack_bimanual_v1":(
    CarryEventSpec("mid_boundary1","RedCubeMid",0,"boundary1_base_settled"),
    CarryEventSpec("top_boundary2","GreenCubeTop",1,"boundary2_mid_settled"),
)}
HARD3_CORRECTION_EVENTS=("mid_boundary1","top_boundary2")
