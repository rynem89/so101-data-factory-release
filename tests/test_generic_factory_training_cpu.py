"""Generic source admission and native-facing input projection negative gates."""
import json
from pathlib import Path
import pytest
from bimanual_so101.data.dataset_manifest import sha, verify_generic_manifest, load_dataset_manifest

def test_exact_variable_manifest(tmp_path):
    data=tmp_path/'dataset';data.mkdir()
    (data/'a').write_bytes(b'abc')
    (data/'export_summary.json').write_text('{}')
    m=tmp_path/'manifest.json';m.write_text(json.dumps({'a':sha(data/'a')}))
    assert verify_generic_manifest(data,m,sha(m))['payload_files']==1
    with pytest.raises(ValueError):verify_generic_manifest(data,m,'0'*64)
    (data/'b').write_bytes(b'bad')
    with pytest.raises(ValueError,match='unmanifested'):verify_generic_manifest(data,m,sha(m))
    (data/'b').unlink();(data/'a').write_bytes(b'def')
    with pytest.raises(ValueError,match='payload mismatch'):verify_generic_manifest(data,m,sha(m))
    (data/'a').unlink()
    with pytest.raises(ValueError,match='missing'):verify_generic_manifest(data,m,sha(m))

@pytest.mark.parametrize('body',['{"../a":"%s"}','{"a":"%s","a":"%s"}','{"/a":"%s"}','{"a\\b":"%s"}'])
def test_invalid_manifest(tmp_path,body):
    p=tmp_path/'m';p.write_text(body % tuple('a'*64 for _ in range(body.count('%s'))))
    with pytest.raises(ValueError):load_dataset_manifest(p,sha(p))

def test_symlink_member(tmp_path):
    root=tmp_path/'data';root.mkdir();outside=tmp_path/'x';outside.write_bytes(b'data')
    try:
        (root/'file').symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation requires elevated privilege or Developer Mode on Windows")
    m=tmp_path/'m';m.write_text(json.dumps({'file':sha(outside)}))
    with pytest.raises(ValueError,match='symlink'):verify_generic_manifest(root,m,sha(m))

@pytest.mark.sim_deps
def test_native_projection_and_prompt():
    import torch
    from bimanual_so101.policies.cosmos_custom import project_batch,ref
    b={'index':torch.tensor([0,1]),'task':['carry','sort'],'action':torch.zeros(2,16,12),'observation.state':torch.zeros(2,12),'action.delta':torch.ones(2,12),'observation.state_deployable_36d':torch.ones(2,36)}
    for k in ref.CAMERAS:b[k]=torch.zeros(2,3,480,480)
    assert set(project_batch(b,['carry','sort']))=={'index','task','action','observation.state',*ref.CAMERAS}
    b['task']=['carry','carry']
    with pytest.raises((ValueError,RuntimeError),match='prompt'):project_batch(b,['carry','sort'])

def test_custom_budget_native_argv(tmp_path):
    from bimanual_so101.policies.cosmos_custom import custom_argv,check_lr
    argv=custom_argv(tmp_path/'data',tmp_path/'out',1000,500)
    assert '--steps=2000' in argv and '--save_freq=1000' in argv and '--policy.scheduler_decay_steps=1000' in argv
    assert check_lr((0.0005,0.00025),500,1000) and check_lr((0.,0.),1000,1000)
    with pytest.raises((ValueError,RuntimeError)):custom_argv(tmp_path/'data',tmp_path/'out',100,20)

def test_stage2_sidecar_exact_binding():
    from bimanual_so101.data.dataset_manifest import verify_stage2_receipt_binding
    m={'payload_files':3,'all_file_sha256':{'meta/info.json':'a','data/rows.parquet':'b','videos/cam.mp4':'c','export_summary.json':'d'}}
    sm={'quality_checks':{'stage2_causal_36d_receipt_sha256':'receipt','sha256_count':3,'causal_36d_verified':True,'ffprobe_verified':True,'ffprobe_mismatches':0}}
    cr={'export_file_sha256':{'meta/info.json':'a','data/rows.parquet':'b'}}
    verify_stage2_receipt_binding(sm,cr,'receipt',m)
    with pytest.raises(ValueError,match='quality'):verify_stage2_receipt_binding(sm,cr,'other',m)
    sm['quality_checks']['sha256_count']=2
    with pytest.raises(ValueError,match='quality'):verify_stage2_receipt_binding(sm,cr,'receipt',m)
    sm['quality_checks']['sha256_count']=3
    del cr['export_file_sha256']['data/rows.parquet']
    with pytest.raises(ValueError,match='nonvideo'):verify_stage2_receipt_binding(sm,cr,'receipt',m)
