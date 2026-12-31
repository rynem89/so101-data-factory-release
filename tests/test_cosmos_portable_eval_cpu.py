"""CPU tests distinguish real saved preprocessing from intentionally mocked inference."""
import os,sys
from pathlib import Path
import numpy as np
import pytest
from bimanual_so101.policies import cosmos_recipe as r
from bimanual_so101.policies.cosmos_portable import CosmosBackend,verify_bundle,load_processors,raw_obs
from bimanual_so101.policies.cosmos_anchor_gate import source_anchors,measure_gate,manifest_sha,pregrasp_tick
from bimanual_so101.policies.server_manager import build_policy_server_command

def test_pregrasp_h8_ends_before_first_departure():
    jaw=np.r_[np.linspace(0,.7854,30),np.full(20,.7854),.75624,.72708,.69792,np.zeros(50)]
    assert pregrasp_tick(jaw)==42
    assert np.allclose(jaw[42:50],.7854) and jaw[50]<.7854
    with pytest.raises(ValueError):pregrasp_tick(np.linspace(0,.7854,100))
    with pytest.raises(ValueError):pregrasp_tick(np.r_[np.zeros(30),np.full(3,.7854),.7,np.zeros(70)])

def test_server_contract():
    kw=dict(policy_type="cosmos3_edge",policy_path="/tmp/ema",lerobot_python=sys.executable,cosmos_hub_cache="/tmp/vendor-cache",cosmos_manifest_sha="a"*64,dtype="bfloat16")
    cmd=build_policy_server_command(**kw)
    assert "serve_cosmos_portable.py" in cmd[1]
    for key,bad in (("device","cpu"),("execution_horizon",4),("flow_seed",1),("host","0.0.0.0"),("cosmos_manifest_sha",None)):
        with pytest.raises(ValueError):build_policy_server_command(**dict(kw,**{key:bad}))
    assert "serve_policy.py" in build_policy_server_command(policy_type="act",policy_path="/tmp/act",lerobot_python=sys.executable)[1]

@pytest.fixture(scope="module")
def actual():
    bundle=os.getenv("SO101_COSMOS_CPU_EMA");data=os.getenv("SO101_COSMOS_CPU_DATASET")
    if not bundle or not data:pytest.skip("optional user-owned native local data/model fixture")
    assert os.getenv("CUDA_VISIBLE_DEVICES")==""
    return Path(bundle),source_anchors(Path(data))

def test_actual_public_training_anchors(actual):
    bundle,anchors=actual
    assert len(verify_bundle(bundle))==10 and len(anchors)==12
    pre=[(i,y) for i,q,y,im in anchors if i["phase"]=="pregrasp"]
    assert [(i["episode"],i["tick"]) for i,y in pre]==[(0,100),(25,100),(50,101),(75,100)]
    for i,y in pre:
        assert np.allclose(y[:8,5],.7854,atol=1e-6) and y[8,5]<y[7,5]-1e-6
    result=[{"anchor":i,"prediction":y.tolist()} for i,q,y,im in anchors]
    assert measure_gate(result,anchors)["passed"]
    result[0]["prediction"][0][0]=100
    assert not measure_gate(result,anchors)["passed"]
    result[0]["anchor"]={"wrong":True}
    with pytest.raises(ValueError):measure_gate(result,anchors)

@pytest.mark.sim_deps
def test_native_saved_processor_and_mock_wire(actual):
    import torch
    bundle,anchors=actual
    cfg,pre,post=load_processors(bundle,"cpu")
    info,q,target,rgb=anchors[0];prompt=r.recipe()["prompt"]
    a=pre(raw_obs(q,rgb,prompt))
    assert a["observation.state"].shape==(1,12)
    assert any(tuple(x.shape)==(1,3,1,320,192) for x in a.values() if isinstance(x,torch.Tensor))
    class Mock:
        def reset(self):pass
        def predict_action_chunk(self,obs):
            assert "observation.state" in obs
            return torch.randn(1,16,12)*.1
    b=CosmosBackend(bundle,None,device="cpu",mock_components=(Mock(),cfg,pre,post))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    from qualify_cosmos_portable import direct_wire
    proof=direct_wire(b,info,q,rgb)
    assert proof["direct_wire_max_abs_rad"]==0 and proof["batch_direct_wire_max_abs_rad"]==0
    b.reset(episode_id=1,reset_epoch=1,task_prompt=prompt)
    kw=dict(episode_id=1,reset_epoch=1,control_tick=0,generation_id=0,q_measured_12=q,obs_deployable_36d=None,images=rgb,task_prompt=prompt)
    for bad in ({"reset_epoch":2},{"task_prompt":"different"},{"noise":np.zeros((1,16,12),np.float32)}):
        with pytest.raises(ValueError):b.infer_chunk(**dict(kw,**bad))
