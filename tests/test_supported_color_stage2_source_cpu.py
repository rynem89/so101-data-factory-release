"""Physical source fixture supplied explicitly; never synthesizes or redistributes measured data."""
import copy, json, os, hashlib
from pathlib import Path
import pytest
from bimanual_so101.factory.tasks.multicolor_stage2_admission import EXACT,load_proof,verify_source,verify_receiver
from bimanual_so101.factory.profiles import validate_stage1_cert_gate
from bimanual_so101.data.batched_factory import extract_stage2_task_episode_export_bundle

@pytest.fixture(scope='module')
def evidence():
    raw=os.environ.get('SO101_SUPPORTED_COLOR_ACTUAL_PROOF')
    if not raw: pytest.skip('external exact actual source proof not supplied')
    path=Path(raw); d=json.loads(path.read_text()); proof=load_proof(path,hashlib.sha256(path.read_bytes()).hexdigest())
    return d,proof

def test_actual_standard_gate_metadata(evidence):
    d,proof=evidence; o=json.loads(Path(d['owner']).read_text())
    gate=validate_stage1_cert_gate(Path(d['receipt']),expected_task_id='multicolor_cube_sort_v1',expected_receipt_sha256=d['receipt_sha256'],expected_run_request_digest=o['run_request_digest'],supported_source_proof=proof,owner_receipt_path=Path(d['owner']),robot_usd_path=Path(o['dual_asset_contract']['physical_usd_path']),require_robot_usd_sha=True,require_owner_provenance=True)
    assert gate['ready_for_stage2_render'] is True
    c=verify_source(d['receipt'],d['owner'],EXACT['receipt_sha256'],proof)
    assert c['receiver']['actual_receiver_substeps']==1437
    bundle=extract_stage2_task_episode_export_bundle('multicolor_cube_sort_v1',c['record'],c['ledger'],supported_source_context=c)
    assert bundle['task_metadata']['cross_arm_handover_verified'] is False
    assert bundle['task_metadata']['supported_cross_arm_relay_verified'] is True
    assert bundle['task_prompt']=='Match colors: Red->Center, Blue->Right, Green->Left'

def test_actual_reject_changed_clock_and_missing_receiver(evidence):
    d,_=evidence; trace=json.loads(Path(d['trace']).read_text())
    old=copy.deepcopy(trace); old['native_substeps']=[r for r in old['native_substeps'] if r.get('phase')!='receiver']
    with pytest.raises(ValueError,match='missing complete actual receiver'): verify_receiver(old,1830)
    altered=copy.deepcopy(trace); next(r for r in altered['native_substeps'] if r.get('phase')=='receiver')['t_s']+=.001
    with pytest.raises(ValueError,match='timestamp/order'): verify_receiver(altered,1830)

def test_reject_wrong_source_and_hash(evidence,tmp_path):
    d,proof=evidence
    with pytest.raises(ValueError,match='exact reviewed native bytes'): verify_source(d['receipt'],d['owner'],'0'*64,proof)
    altered=dict(d,trace_sha256='0'*64); p=tmp_path/'proof.json';p.write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='exact independently reviewed'): load_proof(p,hashlib.sha256(p.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='reviewed supported color source proof required'): verify_source(d['receipt'],d['owner'],d['receipt_sha256'],None)
    old=os.environ.get('SO101_SUPPORTED_COLOR_OLD_TRACE')
    if old:
        with pytest.raises(ValueError,match='missing complete actual receiver'): verify_receiver(json.loads(Path(old).read_text()),1830)
