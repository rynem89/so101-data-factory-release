import hashlib
import json
from pathlib import Path
import subprocess
import shutil

import numpy as np
import pytest
from bimanual_so101.factory.quality_report import vector_metrics, safe_manifest, scan_decoded_rgb, strict_owner


def test_joint_motion_and_causal_tracking():
    q=np.zeros((3,12)); qd=q.copy(); commands=q.copy(); qd[1,0]=.051; qd[1,6]=.051; qd[0,5]=1.; qd[0,11]=1.
    commands[0,0]=.03; q[1,0]=.02
    both,tr,vel=vector_metrics(q,qd,commands)
    assert both.tolist()==[False,True,False]
    np.testing.assert_allclose(tr,[.01,0]); assert vel[0]==1
    with pytest.raises(ValueError): vector_metrics(q[:,:11],qd,commands)


def test_payload_manifest_fail_closed(tmp_path):
    p=tmp_path/'x.txt'; p.write_text('hello'); h={'x.txt':hashlib.sha256(p.read_bytes()).hexdigest()}
    assert safe_manifest(tmp_path,h,{})['verified']
    p.write_text('changed'); assert not safe_manifest(tmp_path,h,{})['verified']
    with pytest.raises(ValueError): safe_manifest(tmp_path,{'../outside':'0'*64},{})
    p.write_text('hello'); (tmp_path/'export_summary.json').write_text(json.dumps({'a':1}));
    assert safe_manifest(tmp_path,h,{'a':1})['verified']
    with pytest.raises(ValueError): safe_manifest(tmp_path,h,{'a':2})
    (tmp_path/'extra.bin').write_bytes(b'x');
    with pytest.raises(ValueError): safe_manifest(tmp_path,h,{'a':1})


def test_owner_cleanup_gate():
    o={'status':'pass','stages':{'stage1':{'status':'pass','exit_code':0,'pgid_reaped':True,'post_idle_verified':True,'cleanup_completed':True,'wall_s':1,'peak_vram_mib':1,'cap_vram_mib':2}}}
    assert strict_owner(o,'stage1')['exit_code']==0
    o['stages']['stage1']['cleanup_completed']=False
    with pytest.raises(ValueError): strict_owner(o,'stage1')


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('timeout'),reason='CPU ffmpeg/timeout absent')
def test_true_decoded_black_frozen_and_moving(tmp_path):
    def mk(name,values):
        path=tmp_path/name
        b=np.repeat(np.asarray(values,dtype=np.uint8),32*32*3).tobytes()
        subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','32x32','-r','20','-i','-','-an','-c:v','libx264','-bf','0','-pix_fmt','yuv420p','-threads','1',str(path)],input=b,check=True,timeout=20)
        return path
    black=scan_decoded_rgb(mk('black.mp4',[0]*25),32,32,25,20)
    assert black['frames']==25 and black['black_frames']==25 and black['frozen_ge_1s']
    moving=scan_decoded_rgb(mk('moving.mp4',[90,200]*12+[90]),32,32,25,20)
    assert moving['black_frames']==0 and not moving['frozen_ge_1s'] and moving['max_pts_err_s']==0
    with pytest.raises(ValueError): scan_decoded_rgb(tmp_path/'moving.mp4',32,32,24,20)
