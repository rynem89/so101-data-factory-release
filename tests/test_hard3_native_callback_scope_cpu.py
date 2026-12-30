"""Run the actual nested production replan callback, with explicit CPU-only mock physics/planner."""
import ast
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
import pytest
@pytest.mark.parametrize("corrected",[False,True])
def test_exact_production_nested_callback_source_events(corrected):
    p=Path(__file__).resolve().parents[1]/"src/bimanual_so101/data/batched_factory.py"
    a=ast.parse(p.read_text())
    func=next(x for x in ast.walk(a) if isinstance(x,ast.FunctionDef) and x.name=="_coop_bi_replan")
    calls=[]
    def planner(**kw): calls.append(kw); return N(phase_tape_12d=np.zeros((2,12)),phase_motion_sha256="c"*64,clearance_report={"measured_post_release_escape":None})
    def mid_record(res,boundary_tick): ev.phase2_replan_info={}
    def top_record(res,boundary_tick): ev.phase3_replan_info={}
    ev=N(reset_verified=True,failure=None,flags={"boundary1_base_settled":True,"boundary2_mid_settled":True},
      spec=N(contact_N=.05,lift_min_z_m=.06),phase2_replan_info=None,phase3_replan_info=None,
      revalidate_boundary1_at_replan=lambda f,boundary_tick:N(),revalidate_boundary2_at_replan=lambda f,boundary_tick:N(),
      record_mid_replan=mid_record,record_top_replan=top_record)
    state=np.r_[0.,0.,.12,1.,0.,0.,0.,np.zeros(6)]
    frame=N(q=np.zeros((2,6)),qd=np.zeros((2,6)),target=np.zeros((2,6)),t_s=1.,
      objects={"RedCubeMid":state,"GreenCubeTop":state.copy()},
      object_pad_forces={"RedCubeMid":np.array([[.3,.4],[0.,0.]]),"GreenCubeTop":np.array([[0.,0.],[.3,.4]])})
    ns={"Any":object,"Path":Path,"np":np,"batch":[{"seed":123,"scene_params":{"red_source_xy_usd":[0.,0.],"green_source_xy_usd":[0.,0.]}}],
        "batch_idx":7,"task_id":"cooperative_stack_bimanual_v1","capture_simscale_source_boundary":True,
        "enable_simscale_grasp_correction":corrected,"_carry_events":[{}],"_carry_applied":[{}],"emb_spec":N(),"max_control_steps":2000,
        "replan_mid_stack_from_measured_base":planner,"replan_top_stack_from_measured_mid":planner}
    if corrected:
        from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,capture_rigid_event
        from bimanual_so101.factory.hard3_grasp_correction import SourceGraspReference,_obj_pose_usd_xyzw_to_sg_se3
        from bimanual_so101.schedulegen.kinematics import forward_kinematics
        refs={}
        for es in TASK_EVENTS["cooperative_stack_bimanual_v1"]:
            if es.event not in ("mid_boundary1","top_boundary2"):continue
            event=capture_rigid_event(es,frame,ev,tick=20,task_id="cooperative_stack_bimanual_v1",lane_id="fixture")
            arm=("left","right")[es.arm];j=5+6*es.arm
            ee=forward_kinematics(event["q"][j-5:j],arm).T_tcp
            ob=event["object_wxyz"];pose=_obj_pose_usd_xyzw_to_sg_se3(ob[:3],np.roll(ob[3:7],-1))
            refs[es.event]=SourceGraspReference("SYNTHETIC_ONLY","a"*64,"sg_world_si_m_se3",arm,ee,pose,np.stack([ee,ee]),np.zeros(2))
        ns.update(_carry_refs=refs,simscale_source_cert_sha256="a"*64,simscale_source_cert_npz="SYNTHETIC_ONLY")
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(p),"exec"),ns)
    for tick in (20,40): assert ns["_coop_bi_replan"](0,ev,frame,tick,tick,2000).shape==(2,12)
    assert len(calls)==2
    assert ns["_carry_events"][0]["mid_boundary1"]["lane_id"]=="cooperative_stack_bimanual_v1:b7:l0:s123"
    assert ns["_carry_events"][0]["top_boundary2"]["lane_id"]=="cooperative_stack_bimanual_v1:b7:l0:s123"

    if corrected:
        assert calls[0]["left_rel_tcp_to_cube"].shape==(4,4)
        assert calls[1]["right_rel_tcp_to_cube"].shape==(4,4)
        assert set(ns["_carry_applied"][0])=={"mid_boundary1","top_boundary2"}
