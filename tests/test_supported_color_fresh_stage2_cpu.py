"""Independent actual fresh raw source; reject mismatched immutable proof and falsified samples."""
import copy,hashlib,json,os
from pathlib import Path
import pytest
from bimanual_so101.factory.tasks.multicolor_stage2_admission import load_proof,verify_source,verify_fresh_donor,verify_receiver
from bimanual_so101.factory.profiles import validate_stage1_cert_gate
from bimanual_so101.data.batched_factory import extract_stage2_task_episode_export_bundle

@pytest.fixture(scope='module')
def fresh():
    p=os.environ.get('SO101_SUPPORTED_COLOR_FRESH_PROOF')
    if not p:pytest.skip('authorized actual fresh-source proof not supplied')
    p=Path(p);d=json.loads(p.read_text())
    return d,load_proof(p,hashlib.sha256(p.read_bytes()).hexdigest())

def test_fresh_exact_source_and_standard_gate(fresh):
    d,p=fresh;o=json.loads(Path(d['owner']).read_text())
    c=verify_source(d['receipt'],d['owner'],d['receipt_sha256'],p)
    assert c['ledger']['seed']==996800 and c['ledger']['steps_executed']==1799
    assert c['donor']['actual_donor_substeps']==1482 and c['receiver']['actual_receiver_substeps']==1488
    gate=validate_stage1_cert_gate(Path(d['receipt']),expected_task_id='multicolor_cube_sort_v1',expected_receipt_sha256=d['receipt_sha256'],expected_run_request_digest=o['run_request_digest'],supported_source_proof=p,owner_receipt_path=Path(d['owner']),robot_usd_path=Path(o['dual_asset_contract']['physical_usd_path']),require_robot_usd_sha=True,require_owner_provenance=True)
    assert gate['ready_for_stage2_render'] is True
    bundle=extract_stage2_task_episode_export_bundle('multicolor_cube_sort_v1',c['record'],c['ledger'],supported_source_context=c)
    assert bundle['task_metadata']['supported_cross_arm_relay_verified'] is True and bundle['task_metadata']['cross_arm_handover_verified'] is False

def test_fresh_raw_negatives(fresh):
    d,_=fresh;t=json.loads(Path(d['trace']).read_text())
    for field,value in [('t_s',-1),('GreenCube_pad_forces',[[0,0],[0,0]]),('native_effort',[[4,0,0,0,0,0],[0,0,0,0,0,0]])]:
        u=copy.deepcopy(t);u['native_substeps'][0][field]=value
        with pytest.raises(ValueError):verify_fresh_donor(u)
    u=copy.deepcopy(t);u['native_substeps'].pop(0)
    with pytest.raises(ValueError):verify_fresh_donor(u)
    u=copy.deepcopy(t);next(x for x in u['native_substeps'] if x['phase']=='receiver')['t_s']+=.001
    with pytest.raises(ValueError):verify_receiver(u,1799)

def test_mixed_proof_sources_fail(fresh,tmp_path):
    d,p=fresh;v=dict(d,cert_sha256='5294451e9db5db2546f12ee051bec34ad105aac329022cac0ceca5040a07332c');f=tmp_path/'mixed.json';f.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='exact independently reviewed'):load_proof(f,hashlib.sha256(f.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='exact reviewed native bytes'):verify_source(d['receipt'],d['owner'],'2c0de8ffbaeb1c0be1b5e2d152746e29a591de7a399425c7f26a38fdee822fc0',p)
