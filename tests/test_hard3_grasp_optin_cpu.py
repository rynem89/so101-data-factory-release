"""CPU-only hard3 source identity and strict correction math negatives."""
import hashlib
import numpy as np
import pytest
from bimanual_so101.factory.hard3_grasp_correction import TASK_EVENTS,load_rigid_event_reference,verify_hard3_boundary_corrections,hard3_measured_relation,SourceGraspReference,_obj_pose_usd_xyzw_to_sg_se3
from bimanual_so101.schedulegen.kinematics import forward_kinematics
def test_only_hard3_boundary_events_and_native_source_sha(tmp_path):
    assert set(TASK_EVENTS)=={"cooperative_stack_bimanual_v1"}
    p=tmp_path/"legacy_missing_actual_event.npz";np.savez(p,q_20hz=np.zeros((3,12)))
    es=TASK_EVENTS["cooperative_stack_bimanual_v1"][0]
    with pytest.raises(ValueError,match="SHA mismatch"):
        load_rigid_event_reference(p,"0"*64,"cooperative_stack_bimanual_v1",es)
    with pytest.raises(ValueError,match="Missing actual"):
        load_rigid_event_reference(p,hashlib.sha256(p.read_bytes()).hexdigest(),"cooperative_stack_bimanual_v1",es)
    with pytest.raises(ValueError,match="without native marked tape"):
        verify_hard3_boundary_corrections(p,hashlib.sha256(p.read_bytes()).hexdigest(),{"rigid_carry_corrections":{"mid_boundary1":{}}})
@pytest.mark.parametrize("es",TASK_EVENTS["cooperative_stack_bimanual_v1"])
def test_se3_exact_identity_and_hard_cap(es):
    arm=("left","right")[es.arm];j=5+6*es.arm;q=np.zeros(12)
    obj=np.r_[.03,-.1,.12,1.,0.,0.,0.,np.zeros(6)]
    ee=forward_kinematics(q[j-5:j],arm).T_tcp
    pose=_obj_pose_usd_xyzw_to_sg_se3(obj[:3],np.roll(obj[3:7],-1))
    h="a"*64
    ref=SourceGraspReference("SYNTHETIC",h,"sg_world_si_m_se3",arm,ee,pose,np.stack([ee,ee]),np.zeros(2),source_boundary_tick=10)
    event={"event":es.event,"q":q,"object_wxyz":obj,"tick":11}
    rel,info=hard3_measured_relation(event,es,ref,h)
    assert np.max(np.abs(rel-np.linalg.inv(ee)@pose))<1e-12
    assert info["correction_trans_mm"]<1e-7
    with pytest.raises(ValueError,match="source_digest"):
        hard3_measured_relation(event,es,ref,"b"*64)
    event["object_wxyz"]=obj.copy();event["object_wxyz"][0]+=.020
    with pytest.raises(ValueError,match="exceeds cap"):
        hard3_measured_relation(event,es,ref,h)
