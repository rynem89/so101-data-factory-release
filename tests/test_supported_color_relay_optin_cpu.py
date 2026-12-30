"""Independent CPU route contract tests; external accepted reference only opt-in."""
import os,pathlib,json,hashlib
from types import SimpleNamespace
import numpy as np,pytest
from scipy.spatial.transform import Rotation
from bimanual_so101.factory.tasks.multicolor_cube_sort import same_color_bin_rgb,format_multicolor_sort_prompt,validate_same_color_plan,validate_multicolor_sort_overrides,TARGET_CUBE_COLORS_RGB,SAME_COLOR_CONTRACT
from bimanual_so101.factory.evaluators_multicolor_sort import MulticolorCubeSortTaskEvaluator
from bimanual_so101.factory.task_evaluators import MultiObjectFrame
from bimanual_so101.data import multicolor_relay_runtime as r
C={'RedCube':'BinCenter','BlueCube':'BinRight','GreenCube':'BinLeft'}
def test_same_color_source_semantics():
 assert format_multicolor_sort_prompt(C)=='Match colors: Red->Center, Blue->Right, Green->Left'
 colors=same_color_bin_rgb(C);assert colors=={bn:list(TARGET_CUBE_COLORS_RGB[c]) for c,bn in C.items()}
 sp={'color_to_bin':C,'color_match_contract':SAME_COLOR_CONTRACT,'bin_colors_rgb':colors,'prompt':format_multicolor_sort_prompt(C)}
 assert validate_same_color_plan(sp,{'color_to_bin':C})==colors
 for change in ({'prompt':'Sort Red->Center, Blue->Right, Green->Left'},{'bin_colors_rgb':{**colors,'BinCenter':[0,0,0]}},{'color_match_contract':'legacy_position_only'}):
  with pytest.raises(ValueError):validate_same_color_plan({**sp,**change},{'color_to_bin':C})
 with pytest.raises(ValueError):validate_multicolor_sort_overrides({'include_yellow_cube':True})
def test_default_internal_legacy_and_explicit_relay_metric_distinct():
 lim=np.tile([-2.,2.],(2,6,1));legacy=MulticolorCubeSortTaskEvaluator(lim,[]);relay=MulticolorCubeSortTaskEvaluator(lim,[],supported_relay=True)
 assert 'supported_cross_arm_relay_verified' not in legacy.flags and 'supported_cross_arm_relay_verified' in relay.flags
 for ev in (legacy,relay):ev.reset_verified=True;ev.flags.update({k:True for k in ev.flags})
 assert legacy.success and not relay.success;relay.flags['cross_arm_handover_verified']=False;assert relay.success
 relay.flags['supported_cross_arm_relay_verified']=False;assert not relay.success

def test_actual_receiver_raw_callback_fixture_and_negative_clock():
 # Synthetic static SE(3) frame only; verifies capture schema/clock, NOT success in a simulator.
 D=object.__new__(r.Relay);D.phase='receiver';D.receiver_last_t=0.;D.left_streak=0;D.subtrace=[];D.diagnostic={};D.ev=SimpleNamespace(flags={'supported_cross_arm_relay_verified':False})
 q=np.asarray(r.HOME);tcp=np.array([np.linalg.inv(r.T_SG_FROM_USD)@r.forward_kinematics(q[i,:5],arm).T_tcp@np.linalg.inv(r.NATIVE_TCP_TO_SG_TCP) for i,arm in enumerate(('left','right'))]);state=np.r_[0.,-.27,.12,1.,0.,0.,0.,np.zeros(6)]
 def fr(t):return MultiObjectFrame(t,{'GreenCube':state.copy()},q.copy(),np.zeros((2,6)),q.copy(),np.zeros((2,6)),np.zeros((2,6)),tcp.copy(),tcp.copy(),tcp[:,:3,3],{'GreenCube':np.array([[.8,.8],[0.,0.]])},{},(),np.array([.05,.05]))
 for i in range(17):D.post(i//3,i%3,fr((i+1)/60))
 assert not D.ev.flags['supported_cross_arm_relay_verified'] and len(D.subtrace)==17
 D.post(5,2,fr(18/60));assert D.ev.flags['supported_cross_arm_relay_verified'] and len(D.subtrace)==18 and all(row['left_bilateral_lift'] for row in D.subtrace);assert D.subtrace[-1]['left_streak']==18 and D.subtrace[-1]['GreenCube_pad_forces']==[[.8,.8],[0.,0.]]
 with pytest.raises(ValueError):D.post(6,0,fr(20/60))

def test_optional_exact_external_source():
 P=os.environ.get('SO101_TEST_SORT_PLAN');S=os.environ.get('SO101_TEST_SORT_REFERENCE')
 if not P or not S:pytest.skip('authorized external proof not supplied')
 P=pathlib.Path(P);jp=P/'multicolor_cube_sort_v1_randomized_seed993826.json';npz=P/'multicolor_cube_sort_v1_randomized_seed993826.npz';a=np.load(npz,allow_pickle=False)['joint_targets_12d'].astype(float);case={'seed':993826,'json_path':str(jp),'npz_path':str(npz)};D=r.Relay(case,a,S);assert D.initial_prefix(a).shape==(554,12)
 with pytest.raises(ValueError):r.Relay({**case,'seed':1},a,S)
 with pytest.raises(ValueError):r.Relay(case,a[:-1],S)
