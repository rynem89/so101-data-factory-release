from __future__ import annotations
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_portable_dual_assets import prepare,normalize_wrapper
from bimanual_so101.core import dual_assets as da

def test_bad_source_and_noncanonical_wrapper_no_output(tmp_path):
    out=tmp_path/'never_created'
    with pytest.raises(ValueError,match='source root missing'):prepare(tmp_path/'missing',tmp_path/'bad.usd',out,True)
    assert not out.exists()
    with pytest.raises(ValueError,match='noncanonical authored wrapper'):normalize_wrapper('camera_equipped/robotstudio_camera.usda',b'@/unverified/standard/x.usd@')

def test_actual_portable_setup_and_guided_composition_gate(tmp_path):
    old_ana=os.getenv('SO101_ANALYTICAL_USD_PATH'); old_phys=os.getenv('SO101_ROBOT_USD_PATH')
    if not old_ana or not old_phys:pytest.skip('Local licensed original asset environment not supplied')
    old=Path(old_ana).resolve().parent.parent; phys=Path(old_phys).resolve(); out=tmp_path/'portable'
    preview=prepare(old,phys,out,False);assert preview['status']=='CPU_INPUT_PREVIEW_PASS_NOT_CALIBRATED' and not out.exists()
    actual=prepare(old,phys,out,True);assert actual['status']=='CPU_PORTABLE_COMPOSITION_PASS_NOT_PHYSICAL' and actual['original_inputs_unchanged'] is True
    assert actual['calibration_proof']['exact_joint_parity'] is True and len(actual['calibration_proof']['composed_layers'])==19
    with pytest.raises(ValueError,match='destination must be a new'):prepare(old,phys,out,True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    def call(*args):return subprocess.run([sys.executable,str(ROOT/'scripts/so101_factory.py'),*args,'--json'],cwd=ROOT,env=env,capture_output=True,text=True,check=False)
    bundle=tmp_path/'plans'; p=call('plan','--config',str(ROOT/'configs/factory/internal_diagnostics/cube_stack_n1.yaml'),'--count','1','--seed-base','1007520','--out-dir',str(bundle));assert p.returncode==0,p.stderr
    common=['stage1-bridge','--bundle-dir',str(bundle),'--task','cube_stack_v1','--profile','canonical_n1','--require-dual-assets','--robot-usd-path',str(out/'source_physx_native_hulls_GEOMETRY_ONLY.usd')]
    p=call(*common,'--analytical-usd-path',actual['analytical_usd_path'],'--analytical-manifest-path',actual['analytical_manifest_path'],'--analytical-manifest-sha256',actual['analytical_manifest_sha256']);assert p.returncode==0,p.stderr
    d=json.loads(p.stdout);assert d['live_dispatch_ready'] is True and d['dual_asset_calibration_verified'] is True and d['dual_asset_calibration_proof']['exact_joint_parity'] is True
    # Same-byte original wrappers relocated into a private tree: contract hashes pass, composition escapes. Guided CLI must refuse.
    bad=tmp_path/'absolute_wrapper';shutil.copytree(out,bad);ma=bad/'camera_equipped/portable_manifest.json';an=bad/'camera_equipped/robotstudio_camera.usda'
    for rel in ('camera_equipped/robotstudio_camera.usda','camera_equipped/robotstudio_camera_source.usda'):shutil.copyfile(old/rel,bad/rel)
    ma.write_text(json.dumps(da.build_portable_analytical_manifest_payload(lineage='original_content_relocated'),indent=2)+'\n');h=da.sha(ma)
    assert da.build_asset_contract(out/'source_physx_native_hulls_GEOMETRY_ONLY.usd',an,ma,h)['manifest_lineage']=='portable_root_relative_original_bytes'
    p=call(*common,'--analytical-usd-path',str(an),'--analytical-manifest-path',str(ma),'--analytical-manifest-sha256',h);assert p.returncode==4,p.stderr
    d=json.loads(p.stdout);assert d['status']=='BRIDGE_REFUSED' and 'composed analytical layer dependency mismatch' in d['error'] and 'next_guarded_stage1_command' not in d
