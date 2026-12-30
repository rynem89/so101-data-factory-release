"""Source diagnostic CPU contracts; no GPU and no claims from synthetic recorder fixture."""
import os,json
from pathlib import Path
import numpy as np
import pytest
from bimanual_so101.factory.tasks import get_task_spec
from bimanual_so101.factory.generators import get_generator
from bimanual_so101.factory.stage_bridge import STAGE1_BRIDGEABLE_TASKS
from bimanual_so101.factory.handled_box.bundle import SourceBundle,PINS,MANIFEST
from bimanual_so101.factory.handled_box.recording import DiagnosticRecorder,CAMERAS
TASK='handled_loaded_box_source_v1'
class TestWriter:
 __test__=False
 def __init__(self,p):self.path=p;self.closed=False;self.is_stub=False;self.frame_count=0
 def write_frame(self,a):self.frame_count+=1
 def close(self):self.closed=True;self.path.write_bytes(b'CPU TEST ONLY')
def fixture(tmp_path):
 r=DiagnosticRecorder(tmp_path,writer_factory=TestWriter);q=np.arange(24,dtype=np.float32).reshape(2,12)/100;qd=q*.1;a=q+.01;reset=np.full(12,.1,np.float32)
 for i in range(2):r.capture(240+6*i,{n:np.full((480,480,3),i+j,np.uint8) for j,n in enumerate(CAMERAS)},q[i],qd[i],a[i],np.zeros((21,13)))
 st=np.concatenate([q,qd,np.vstack([reset,a[:-1]])],1);out={'guard_fail':[None],'rec_obj20':[np.zeros((2,21,13),np.float32)],'rec_phase':[['approach','home']],'rec_q20':[q],'rec_qd20':[qd],'rec_a12':[a],'rec_applied12':[a.copy()],'rec_s36':[st],'rec_ts':[[0.,.05]],'rec_tick_id':[[0,1]],'reset_held_target_12':[reset]}
 r.close();return r,out
def test_task_registered_but_not_stage1_or_generic():
 t=get_task_spec(TASK);t.validate();assert t.arm_mode=='bimanual_coupled' and len(t.scene_spec.objects)==22
 assert not t.qualification.gpu_physics_qualified and TASK not in STAGE1_BRIDGEABLE_TASKS
 g=get_generator(t.default_generator_id);assert TASK in g.supported_tasks and g.qualification.status=='blocked'
 with pytest.raises(NotImplementedError):g.plan_episode(t,None,0)
def test_source_missing_or_changed_manifest(tmp_path):
 with pytest.raises(RuntimeError,match='manifest'):SourceBundle.load(tmp_path)
 (tmp_path/'manifest.json').write_text(json.dumps(MANIFEST))
 with pytest.raises(RuntimeError,match='source bundle file'):SourceBundle.load(tmp_path)
def test_causal_positive_contract_fake_video_only(tmp_path):
 r,x=fixture(tmp_path);meta=r.finish(x,252,True,probe=lambda _:dict(frames=2,width=480,height=480,fps=20.))
 assert meta['status']=='PASS_THREE_CAMERA_CAUSAL_DIAGNOSTIC_ONLY' and meta['not_lerobot_dataset'] and meta['no_training_export']
 with np.load(tmp_path/'diagnostic_frames.npz',allow_pickle=False) as n:assert np.array_equal(n['applied_action'],x['rec_applied12'][0]) and n['physics_step'].tolist()==[240,246]
@pytest.mark.parametrize('kind',['missing','clock','state','action','prior','guard','decode','objects','requested'])
def test_fail_closed_mismatch(tmp_path,kind):
 r,x=fixture(tmp_path);ok=True;steps=252;probe=lambda _:dict(frames=2,width=480,height=480,fps=20.)
 if kind=='missing':r.rows.pop()
 elif kind=='clock':steps=251
 elif kind=='state':x['rec_q20'][0][0,0]+=.2
 elif kind=='action':x['rec_applied12'][0][0,0]+=.2
 elif kind=='prior':x['rec_s36'][0][1,24]+=.2
 elif kind=='objects':x['rec_obj20'][0][0,0,0]+=.2
 elif kind=='requested':x['rec_a12'][0][0,0]+=.2
 elif kind=='guard':ok=False
 elif kind=='decode':probe=lambda _:dict(frames=1,width=480,height=480,fps=20.)
 with pytest.raises(RuntimeError):r.finish(x,steps,ok,probe=probe)
 assert not (tmp_path/'diagnostic_camera_receipt.json').exists() and not (tmp_path/'diagnostic_frames.npz').exists()
def test_missing_camera_cannot_write_frame(tmp_path):
 r=DiagnosticRecorder(tmp_path,writer_factory=TestWriter)
 with pytest.raises(RuntimeError,match='missing camera'):r.capture(240,{},np.zeros(12),np.zeros(12),np.zeros(12),np.zeros((21,13)))
 assert not r.rows and not r.writers
def test_actual_external_source_optional():
 raw=os.environ.get('SO101_HANDLED_BOX_TEST_SOURCE')
 if not raw:pytest.skip('authorized local source bundle not provided')
 b=SourceBundle.load(raw);assert b.verify_reference()['prior_controls']==843 and sum(len(v) for v in b.plan()[0].values())==755
 assert len(b.state0())==21

def test_actual_ffmpeg_three_stream_cpu_encoder(tmp_path):
 import shutil
 if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):pytest.skip('native video tools absent')
 r=DiagnosticRecorder(tmp_path);q=np.zeros((2,12),np.float32);a=np.ones((2,12),np.float32)*.01
 for i in range(2):r.capture(240+6*i,{n:np.full((480,480,3),10*i+j,np.uint8) for j,n in enumerate(CAMERAS)},q[i],q[i],a[i],np.zeros((21,13)))
 r.close();x={'guard_fail':[None],'rec_obj20':[np.zeros((2,21,13),np.float32)],'rec_phase':[['approach','home']],'rec_q20':[q],'rec_qd20':[q],'rec_a12':[a],'rec_applied12':[a],'rec_s36':[np.concatenate([q,q,np.vstack([q[0],a[0]])],1)],'rec_ts':[[0.,.05]],'rec_tick_id':[[0,1]],'reset_held_target_12':[q[0]]}
 m=r.finish(x,252,True);assert all(v['frames']==2 and v['fps']==20. for v in m['videos'].values())
 # Synthetic two-frame CPU media fixture only; it is deliberately not a qualified physical owner.
 from bimanual_so101.data.lerobot_v3_exporter import write_unified_lerobot_v3_from_streamed_episodes,validate_lerobot_v3_layout
 import pyarrow.parquet as pq
 with np.load(tmp_path/'diagnostic_frames.npz',allow_pickle=False) as z:states={k:z[k] for k in z.files}
 with np.load(tmp_path/'diagnostic_rgb_samples.npz',allow_pickle=False) as z:rgbs={k:[z[k]] for k in CAMERAS}
 dest=tmp_path/'CPU_TEST_ONLY_dataset';write_unified_lerobot_v3_from_streamed_episodes(dest,[{'episode_index':0,'accepted':True,'task_prompt':'CPU synthetic fixture ONLY','states_12':states['q'],'states_36':states['state36'],'actions_12':states['applied_action'],'actions_delta_12':states['applied_action']-states['q'],'video_paths':{c:tmp_path/(c+'.mp4') for c in CAMERAS}}],fps=20,camera_keys=CAMERAS,rgb_samples_per_cam=rgbs,category_tag='CPU_TEST_ONLY',require_accepted=True)
 assert validate_lerobot_v3_layout(dest)['num_frames']==2
 t=pq.read_table(dest/'data/chunk-000/file-000.parquet');assert np.array_equal(np.asarray(t['action'].to_pylist(),np.float32),a) and 'objects_xyzw' not in t.column_names
 assert not (tmp_path/'receipt.json').exists() # never pass actual export admission


def test_high_shelf_geometry_reference():
 from bimanual_so101.factory.handled_box.evaluator import START,GOAL
 t=get_task_spec(TASK); assert np.array_equal(START,[0.,-.15,0.]) and np.array_equal(GOAL,[0.,0.,.12])
 assert t.scene_spec.objects[1].dimensions_m['support_height']==.12

def test_forward_static_native_readback_cpu():
 import sys,importlib
 scripts=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(scripts));p=importlib.import_module('preview_handled_box_source')
 a={'actual_q12':[0]*12,'actual_qd12':[0]*12,'actual_arm_root_world_xyzw':[[0,0,0,0,0,0,1]]*2,'actual_objects':{str(i):{'pose_local_xyz_xyzw':[0,0,0,0,0,0,1],'com_velocity':[0]*6} for i in range(22)}}
 import copy
 b=copy.deepcopy(a);b['actual_objects']['0']['pose_local_xyz_xyzw'][-1]=-1;assert p.same_readback(a,b)
 b['actual_objects']['0']['pose_local_xyz_xyzw'][0]=.002
 with pytest.raises(RuntimeError,match='static body moved'):p.same_readback(a,b)
 b=copy.deepcopy(a);b['actual_arm_root_world_xyzw'][0][0]=.002
 with pytest.raises(RuntimeError,match='static arm mount moved'):p.same_readback(a,b)

def test_exact_source_phase_and_pose_contract():
 raw=os.environ.get('SO101_HANDLED_BOX_TEST_SOURCE')
 if not raw:pytest.skip('authorized exact local source bundle not provided')
 b=SourceBundle.load(raw);tapes,bases,rel=b.plan();state=b.state0();assert np.array_equal(state['Box'][:3],[0.,-.15,0.]) and np.allclose(state['Box'][3:7],[1,0,0,0],atol=1e-12)
 assert np.array_equal(rel[:,0,3],[-.11312,.11312]) and len(tapes['release'])==152 and np.array_equal(bases[:,0,3],[-.18,.18]) and np.array_equal(bases[:,1,3],[-.28,-.28])
 assert b.verify_reference()['prior_standard_lerobot_rows']==843 and b.verify_reference()['prior_static_gui_verified']
