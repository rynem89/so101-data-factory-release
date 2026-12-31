"""Experimental CPU plan contract, never a physical demonstration."""
from __future__ import annotations
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
from bimanual_so101.factory.tasks.cooperative_stack_cpu import TASK_ID,GENERATOR_ID,validate_cooperative_overrides
from bimanual_so101.factory.tasks import get_task_spec
from bimanual_so101.factory.generators import get_generator
from bimanual_so101.factory.contracts import canonical_so101_embodiment
ROOT=Path(__file__).resolve().parents[1]
CFG=ROOT/'configs/factory/examples/cooperative_stack_bimanual_n1_hold.yaml'
# Provide a CPU-only cooperative_stack_cpu_v0 YAML fixture when internal_diagnostics is absent.
if not CFG.is_file() or 'cooperative_stack_cpu_v0' not in CFG.read_text():
 import tempfile as _tf
 _tmp_cfg=Path(_tf.gettempdir())/'so101_cooperative_stack_cpu_hold.yaml'
 _tmp_cfg.write_text('schema_version: so101_factory_config_v1\ntask_id: cooperative_stack_cpu_v0\nprofile_id: cpu_dev_only\nphysics_backend: none\nrenderer_variant: none\ncategory: nominal\ncount: 1\nseed_base: 990500\nallow_unqualified: true\n',encoding='utf-8')
 CFG=_tmp_cfg
def cli(*args):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(ROOT/'src'))
 return subprocess.run([sys.executable,str(ROOT/'scripts/so101_factory.py'),*args,'--json'],cwd=ROOT,env=env,capture_output=True,text=True,check=False)

def test_registered_research_config_and_strict_workspace():
 t=get_task_spec(TASK_ID);g=get_generator(GENERATOR_ID)
 assert t.active_arms==('right','left') and g.supported_tasks==(TASK_ID,) and t.qualification.gpu_physics_qualified is False
 for v in ({'unknown':0},{'left_cube_xy_usd':[0,0]},{'right_cube_yaw_deg':float('nan')},{'stack_target_xy_usd':[True,0]}):
  with pytest.raises(ValueError):validate_cooperative_overrides(v)
 p=cli('plan','--config',str(CFG),'--physics-backend','ov_physx','--renderer','ovrtx_pathtraced');assert p.returncode==4 and json.loads(p.stdout)['status']=='HOLD'
 p=cli('plan','--config',str(CFG),'--seed-base','5000');assert p.returncode==4 and json.loads(p.stdout)['status']=='SEED_CONFLICT'

def test_actual_cooperative_plan_bundle_and_no_bridge(tmp_path):
 out=tmp_path/'plan'
 p=cli('plan','--config',str(CFG),'--category','randomized','--seed-base','1007603','--override','stack_target_xy_usd=[-0.039,-0.231]','--out-dir',str(out));assert p.returncode==0,p.stderr+'\n'+p.stdout
 d=json.loads(p.stdout);assert d['physical_certification'] is False and d['gpu_touched'] is False and d['stage1_handoff_supported'] is False
 e=d['episodes'][0]; c=e['clearance_report'];assert all(c['checks'].values()) and c['stack_xy_error_mm']<=12 and c['stack_z_error_mm']<=8
 assert e['qualification_status']=='unqualified' and e['scene_params']['predicted_base_not_measured'] is True and e['scene_params']['stack_target_xy_usd']==[-.039,-.231]
 pnpz=next(out.glob('*.npz'));a=np.load(pnpz,allow_pickle=False)['joint_targets_12d'];home=np.r_[canonical_so101_embodiment().q_home_left_rad,canonical_so101_embodiment().q_home_right_rad].astype(np.float32)
 assert len(a)<=1500 and np.array_equal(a[0],home) and np.array_equal(a[-1],home)
 split=c['right_ticks'];assert np.array_equal(a[split-1],home) and np.array_equal(a[split],home)
 assert np.all(a[:split,:6]==home[:6]) and np.all(a[split:,6:]==home[6:])
 assert e['phase_events']['right_home_dwell']<e['phase_events']['left_pre_pick'] and c['right_pickup_full_audit']['min_full_approach_margin_mm']>=1 and c['left_pickup_full_audit']['min_full_approach_margin_mm']>=1
 assert (out/'plan_job_manifest.json').is_file()
 p=cli('stage1-bridge','--bundle-dir',str(out),'--task',TASK_ID);assert p.returncode==4 and json.loads(p.stdout)['status']=='BRIDGE_REFUSED' and 'next_guarded_stage1_command' not in json.loads(p.stdout)
