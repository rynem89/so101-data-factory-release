"""Read-only CPU report for actual two-stage factory exports; no new simulator runs."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import threading
import time
from typing import Any


SCHEMA = 'so101_factory_quality_report_v1'
CAMERAS = ('overview', 'left_wrist', 'right_wrist')

def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)

def sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def load(path: Path) -> dict[str, Any]:
    def no_duplicates(items):
        result = {}
        for k, v in items:
            require(k not in result, f'duplicate JSON key {k}')
            result[k] = v
        return result
    obj = json.loads(path.read_text(), object_pairs_hook=no_duplicates)
    require(isinstance(obj, dict), f'expected JSON object: {path.name}')
    return obj

def key(row):
    return str(row['category']), int(row['seed'])

def strict_owner(row, stage):
    s = row['stages'][stage]
    require(row['status'] == 'pass' and s['status'] == 'pass' and s['exit_code'] == 0, f'{stage}: owner not successful')
    require(all(s.get(k) is True for k in ('pgid_reaped', 'post_idle_verified', 'cleanup_completed')), f'{stage}: owner cleanup not proven')
    require(0 < float(s['wall_s']) and math.isfinite(float(s['wall_s'])), f'{stage}: invalid wall time')
    require(float(s['peak_vram_mib']) <= float(s['cap_vram_mib']), f'{stage}: VRAM cap breach')
    return s

def vector_metrics(q, qd, applied, *, move_threshold_rad_s=.05):
    import numpy as np
    require(q.shape == qd.shape == applied.shape and q.ndim == 2 and q.shape[1] == 12 and len(q)>1, 'malformed 12D trace')
    require(bool(np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(applied).all()), 'nonfinite trajectory')
    left = np.max(np.abs(qd[:, :5]), axis=1) > move_threshold_rad_s
    right = np.max(np.abs(qd[:, 6:11]), axis=1) > move_threshold_rad_s
    tracking = np.max(np.abs(q[1:] - applied[:-1]), axis=1)
    velocity = np.max(np.abs(qd), axis=1)
    return left & right, tracking, velocity

def distribution(values):
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    if not len(v): return None
    return {'n': len(v), 'p50': float(np.quantile(v,.5)), 'p95': float(np.quantile(v,.95)), 'max': float(np.max(v))}

def scan_decoded_rgb(path: Path, width: int, height: int, expected_frames: int, fps: int, *, timeout_s: float = 120.0, cmd_override: list[str] | None = None):
    """Exact RGB24 mean and contiguous duplicate frames from CPU ffmpeg, streaming bounded memory.

    Uses portable Python watchdog timer + cross-platform owned-process-tree reaping instead
    of GNU ``timeout`` so identical bounded behavior runs on Linux and native Windows 11.
    """
    import numpy as np
    from bimanual_so101.data.lerobot_v3_exporter import verify_mp4_container
    from bimanual_so101.sim.gpu_guard import (
        close_owned_subprocess_resources,
        reap_owned_child_group,
        spawn_owned_subprocess,
    )

    require(width > 0 and height > 0 and 0 < expected_frames <= 100000 and 0 < fps <= 240, 'invalid video contract')
    require(timeout_s > 0, 'timeout_s must be positive')
    pts = verify_mp4_container(path, expected_frames=expected_frames, expected_width=width, expected_height=height, expected_fps=fps) if cmd_override is None else {'max_pts_err_s': 0.0}
    cmd = cmd_override if cmd_override is not None else [
        'ffmpeg', '-v', 'error', '-nostdin', '-threads', '1', '-filter_threads', '1',
        '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn', '-fps_mode', 'passthrough',
        '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
    ]
    proc = spawn_owned_subprocess(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    timed_out = threading.Event()
    reap_lock = threading.Lock()
    reaped = False

    def _reap_once() -> None:
        nonlocal reaped
        with reap_lock:
            if reaped:
                return
            reaped = True
        reap_owned_child_group(proc, term_seconds=1.5, kill_seconds=1.5)
        close_owned_subprocess_resources(proc)

    def _on_timeout() -> None:
        timed_out.set()
        _reap_once()

    timer = threading.Timer(float(timeout_s), _on_timeout)
    timer.daemon = True
    timer.start()
    previous = None; frames = black = equal_run = longest = 0; min_mean = 255.
    try:
        assert proc.stdout is not None
        size = width * height * 3
        while True:
            try:
                raw = proc.stdout.read(size)
            except (OSError, ValueError):
                if timed_out.is_set():
                    raise ValueError('CPU ffmpeg decode timed out')
                raise
            if timed_out.is_set():
                raise ValueError('CPU ffmpeg decode timed out')
            if not raw:
                break
            require(len(raw) == size, 'truncated RGB frame')
            frames += 1
            require(frames <= expected_frames, 'excess decoded frames')
            rgb_mean = float(np.mean(np.frombuffer(raw, dtype=np.uint8), dtype=np.float64))
            min_mean = min(min_mean, rgb_mean); black += int(rgb_mean < 2.)
            equal_run = equal_run + 1 if previous is not None and raw == previous else 1
            longest = max(longest, equal_run); previous = raw
        try:
            rc = proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired as exc:
            timed_out.set()
            _reap_once()
            raise ValueError('CPU ffmpeg decode timed out') from exc
        if timed_out.is_set():
            raise ValueError('CPU ffmpeg decode timed out')
        require(rc == 0, 'CPU ffmpeg decode failed')
        require(frames == expected_frames, 'decoded frame count mismatch')
    finally:
        import sys as _sys
        timer.cancel()
        # Wait for any in-flight watchdog callback to finish before closing child pipes/handles.
        timer.join(timeout=3.0)
        with reap_lock:
            needs_reap = (not reaped) and (proc.poll() is None)
            if needs_reap:
                reaped = True
        if needs_reap:
            reap_owned_child_group(proc, term_seconds=1.5, kill_seconds=1.5)
        close_owned_subprocess_resources(proc)
        child_stdout = proc.stdout
        if child_stdout is not None and child_stdout is not _sys.stdout and child_stdout is not _sys.stderr:
            try:
                if not child_stdout.closed:
                    child_stdout.close()
            except (OSError, ValueError):
                pass
    return {'frames': frames, 'black_frames': black, 'min_rgb_mean': min_mean, 'longest_bitwise_equal_frames': longest, 'longest_bitwise_equal_seconds': max(0, longest - 1) / fps, 'frozen_ge_1s': longest - 1 >= fps, 'max_pts_err_s': pts['max_pts_err_s']}


def safe_manifest(root, manifest, export_summary):
    from bimanual_so101.core.paths import resolve_safe_manifest_path, validate_portable_manifest_keys
    from bimanual_so101.data.clean100_manifest import verify_dataset_sha256
    validate_portable_manifest_keys(manifest.keys())
    for rel, digest in manifest.items():
        require(isinstance(digest, str) and len(digest) == 64, 'invalid payload manifest hash')
        resolve_safe_manifest_path(root, rel, require_file=True)
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    require(actual-set(manifest) in (set(),{'export_summary.json'}) and not set(manifest)-actual, 'payload inventory differs from exact hash manifest')
    result=verify_dataset_sha256(root,manifest)
    if 'export_summary.json' in actual-set(manifest):
        extra=root/'export_summary.json'
        require(not extra.is_symlink() and load(extra)==export_summary,'unmanifested export summary does not match owner-bound manifest')
        result['unmanifested_summary_sha256']=sha(extra)
    return result

def build_report(stage1_receipt: Path, stage1_owner: Path, stage2_dir: Path, *, robot_usd: Path|None=None, hard3_proof=None, decode=True):
    import numpy as np
    from bimanual_so101.data.clean100_manifest import verify_stage2_causal_36d_export
    from bimanual_so101.data.lerobot_v3_exporter import verify_mp4_container
    from bimanual_so101.factory.profiles import validate_stage1_cert_gate
    started=time.monotonic()
    stage1_receipt=stage1_receipt.resolve(); stage1_owner=stage1_owner.resolve(); stage2_dir=stage2_dir.resolve()
    a=load(stage1_receipt); o1=load(stage1_owner); o2=load(stage2_dir/'owner_receipt.json'); s1=strict_owner(o1,'stage1'); s2=strict_owner(o2,'stage2')
    ds=stage2_dir/'dataset'; root=ds/'lerobot_v3_dataset'; mp=ds/'dataset_manifest.json'; hp=ds/'sha256_manifest.json'; cp=ds/'stage2_causal_36d_receipt.json'
    m=load(mp); hashes=load(hp); c=load(cp); s1sha=sha(stage1_receipt)
    require(o1['artifacts']['stage1_receipt_sha256']==o2['stage1_receipt_sha256']==m['stage1_receipt_sha256']==s1sha,'source receipt lineage mismatch')
    require(o2['artifacts']['stage2_receipt_sha256']==sha(mp) and o2['artifacts']['dataset_sha256_manifest_sha256']==sha(hp) and m['quality_checks']['stage2_causal_36d_receipt_sha256']==sha(cp),'Stage2 manifest/causal hash mismatch')
    require(o1['run_request_digest']==o2['stage1_run_request_digest']==m['stage1_run_request_digest'] and o2['run_request_digest']==m['stage2_run_request_digest'],'run lineage mismatch')
    require(o1['job_identity_digest']==o2['job_identity_digest']==m['job_identity_digest'],'job identity mismatch')
    proof=validate_stage1_cert_gate(stage1_receipt,expected_receipt_sha256=s1sha,owner_receipt_path=stage1_owner,robot_usd_path=robot_usd or Path(o1['robot_usd_path']),require_robot_usd_sha=True,require_owner_provenance=True,expected_run_request_digest=o1['run_request_digest'],expected_job_identity_digest=o1['job_identity_digest'],supported_source_proof=hard3_proof)
    require(proof['ready_for_stage2_render'] is True,'physical Stage1 source gate HOLD')
    ledger=a['ledger']; recs=a['certified_records']; require(len(ledger)==a['attempted_count'] and len(recs)==a['accepted_count'] and len(ledger)==len(recs)+a['rejected_count'],'Stage1 denominator mismatch')
    lm={key(x):x for x in ledger}; rm={key(x):x for x in recs}; require(len(lm)==len(ledger) and len(rm)==len(recs) and set(rm)=={k for k,v in lm.items() if v.get('accepted') is True},'Stage1 duplicate/mismatched accepted rows')
    eps=sorted(m['episode_provenance'],key=lambda x:x['episode_index']); require([x['episode_index'] for x in eps]==list(range(len(eps))) and len(eps)==len(rm)==m['total_episodes'] and {key(x) for x in eps}==set(rm),'Stage2 episode denominator mismatch')
    require(m['seed_ledger']==ledger,'Stage2 seed ledger differs from Stage1')
    sh=safe_manifest(root,hashes,m['export_summary']); require(sh['verified'] is True,'dataset byte hash mismatch')
    contract=load(root/'camera_and_action_contract.json'); order=contract['action_contract']['joint_order']; fps=int(contract['action_contract']['action_fps']); require(len(order)==12 and fps==20 and set(contract['cameras'])==set(CAMERAS),'unexpected camera/action contract')
    sources=[]; rows=[]; concurrency=[]; tracking=[]; velocity=[]; strata=Counter(); export_frames=0
    for ep in eps:
        rec=rm[key(ep)]; lr=lm[key(ep)]; n=int(rec['steps_executed']); require(n==ep['steps_executed'],'episode length mismatch')
        p=Path(rec['cert_npz_path']); p=p if p.is_absolute() else stage1_receipt.parent/p; require(sha(p)==rec['cert_npz_sha256'],'source NPZ digest mismatch')
        with np.load(p,allow_pickle=False) as f: d={k:f[k] for k in ('reset_held_target_12','applied_targets_12','requested_actions_12','q_20hz','qd_20hz','control_tick_ids','timestamps')}
        q,qd,applied=(np.asarray(d[k],dtype=np.float64) for k in ('q_20hz','qd_20hz','applied_targets_12')); require(len(q)==n,'trace length mismatch')
        concurrent,tr,vel=vector_metrics(q,qd,applied); concurrency.extend(concurrent); tracking.extend(tr); velocity.extend(vel); export_frames+=n
        row={'episode_index':ep['episode_index'],'category':ep['category'],'seed':ep['seed'],'frames':n,'measured_both_arm_motion_fraction':float(np.mean(concurrent)),'next_q_tracking_rad':distribution(tr),'peak_measured_joint_speed_rad_s':float(max(vel))}
        def sign(v): return 'negative' if v<0 else ('positive' if v>0 else 'zero')
        coords=[ep.get(k) for k in ('cube_dx_m','cube_dy_m','cube_yaw_deg')]
        if all(isinstance(v,(int,float)) and math.isfinite(v) for v in coords):
            row['reset_stratum']='/'.join(sign(v) for v in coords); strata[row['reset_stratum']]+=1
        else: row['reset_stratum']=None
        rows.append(row); sources.append(dict(d,episode_index=ep['episode_index'],cert_npz_sha256=rec['cert_npz_sha256'],steps_executed=n,guard_interrupted=lr.get('guard_failure') not in (None,''),joint_order=order,action_representation='absolute_q_target_rad',camera_frame_counts={k:n for k in CAMERAS}))
    require(export_frames==m['total_frames']==m['total_frames_rendered'],'export frame denominator mismatch')
    # Recompute native causal check, bind all previously recorded counts and hashes. Camera counts below are independently decoded.
    fresh=verify_stage2_causal_36d_export(root,sources,expected_fps=fps,expected_joint_order=order,expected_action_representation='absolute_q_target_rad')
    require(fresh['ok'] is True and c['ok'] is True,'causal 36D validator HOLD')
    for k in ('checked_episodes','total_rows_checked','first_row_mismatch_count','intra_episode_mismatch_count','request_vs_applied_mismatch_rows','informative_rows','informative_leak_rows','max_q_err','max_qd_err','max_first_row_err','max_intra_prev_applied_err','max_stats_err','source_cert_npz_sha256','export_file_sha256'):
        require(fresh[k]==c[k],f'causal receipt field {k} mismatch')
    import pyarrow.parquet as pq
    ep_table=pq.read_table(root/'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    require(len(ep_table)==len(eps),'episode metadata count mismatch')
    ep_by_index={int(x['episode_index']):x for x in ep_table}; require(set(ep_by_index)==set(range(len(eps))),'duplicate/missing episode metadata')
    camera_results=[]; seen=set()
    for ep in eps:
        i=ep['episode_index']; er=ep_by_index[i]; n=int(ep['steps_executed'])
        for cam in CAMERAS:
            ck='observation.images.'+cam; chunk=int(er[f'videos/{ck}/chunk_index']); fi=int(er[f'videos/{ck}/file_index']); require(chunk>=0 and fi>=0,'invalid video index')
            rel=f'videos/{ck}/chunk-{chunk:03d}/file-{fi:03d}.mp4'; require(rel in hashes and rel not in seen,'video missing, reused or unmanifested'); seen.add(rel)
            cfg=contract['cameras'][cam]; w,h=int(cfg['width']),int(cfg['height'])
            if decode: result=scan_decoded_rgb(root/rel,w,h,n,fps)
            else:
                pts=verify_mp4_container(root/rel,expected_frames=n,expected_width=w,expected_height=h,expected_fps=fps); result={'frames':None,'container_frames':pts['sample_count'],'max_pts_err_s':pts['max_pts_err_s'],'black_frames':None,'frozen_ge_1s':None}
            camera_results.append(dict(result,episode_index=i,camera=cam,sha256=hashes[rel]))
    require(seen=={k for k in hashes if k.endswith('.mp4')},'unmapped extra video')
    categories={k:{'attempted':sum(x['category']==k for x in ledger),'certified':sum(x['category']==k for x in recs),'strict_passed':sum(x['category']==k and x.get('strict_passed') is True for x in ledger),'exported':sum(x['category']==k for x in eps)} for k in sorted({x['category'] for x in ledger})}
    black=sum(int(x['black_frames']) for x in camera_results) if decode else None; frozen=sum(x['frozen_ge_1s'] is True for x in camera_results) if decode else None
    camera_hold=decode and (black>0 or frozen>0)
    combined_wall=float(s1['wall_s'])+float(s2['wall_s']); complete=bool(decode and not camera_hold)
    return {'schema_version':SCHEMA,'status':'PASS_READ_ONLY_REPORT' if complete else ('HOLD_CAMERA_DIAGNOSTIC' if camera_hold else 'HOLD_DECODE_NOT_RUN'),'ok':complete,'gpu_touched':False,'no_new_simulation':True,'public_authorized':False,'implementation':{'quality_report_sha256':sha(Path(__file__)),'causal_validator_sha256':sha(Path(__file__).resolve().parents[1]/'data/clean100_manifest.py'),'mp4_validator_sha256':sha(Path(__file__).resolve().parents[1]/'data/lerobot_v3_exporter.py'),'stage1_validator_sha256':sha(Path(__file__).resolve().parent/'profiles.py')},'inputs':{'stage1_sha256':s1sha,'stage1_owner_sha256':sha(stage1_owner),'stage2_owner_sha256':sha(stage2_dir/'owner_receipt.json'),'dataset_manifest_sha256':sha(mp),'payload_manifest_sha256':sha(hp),'causal_receipt_sha256':sha(cp)},'counts':{'attempted':len(ledger),'certified':len(recs),'rejected':a['rejected_count'],'strict_passed':sum(x.get('strict_passed') is True for x in ledger),'relaxed_passed':sum(x.get('relaxed_passed') is True for x in ledger),'exported':len(eps),'exported_frames':export_frames,'stage0_attempts':None,'stage0_note':'not recorded in these Stage1/2 receipt inputs; do not infer from physical attempts'},'category_strata':categories,'accepted_reset_sign_strata':dict(sorted(strata.items())),'reset_strata_note':'cube dx/dy/yaw sign bins for exported episodes only; not an estimate of target-distribution coverage or rejected-layout yield','metrics':{'both_arm_motion_fraction':float(np.mean(concurrency)),'motion_threshold_rad_s':.05,'motion_threshold_definition':'both arms each have any non-jaw joint measured abs(qd)>0.05 rad/s','next_measured_q_vs_prior_applied_target_max_joint_error_rad':distribution(tracking),'measured_peak_joint_speed_rad_s':distribution(velocity),'velocity_saturation':None,'acceleration_saturation':None,'missing_limits_note':'No independently qualified physical per-joint datasheet limits in report inputs; report observed speed, never imply hardware saturation.'},'camera':{'method':'full decoded RGB24 CPU ffmpeg, black RGB mean<2, contiguous bitwise-identical duration >=1s; static legitimate holds may trigger diagnostic and require inspection','decode_all':decode,'camera_streams':len(camera_results),'decoded_frames':sum(x['frames'] for x in camera_results) if decode else None,'black_frames':black,'frozen_streams':frozen,'max_pts_err_s':max(x['max_pts_err_s'] for x in camera_results),'streams':camera_results},'causal':{k:fresh[k] for k in ('ok','checked_episodes','total_rows_checked','first_row_mismatch_count','intra_episode_mismatch_count','request_vs_applied_mismatch_rows','informative_rows','informative_leak_rows','max_stats_err')},'payload_hashes':sh,'timing':{'stage1_owner_wall_s':float(s1['wall_s']),'stage2_owner_wall_s':float(s2['wall_s']),'sum_owned_stage_wall_s':combined_wall,'stage1_worker_wall_s':a['timing']['total_wall_s'],'stage2_worker_wall_s':m['timing']['total_wall_s'],'stage2_render_encode_s':m['timing']['render_encode_all_s'],'exported_demos_per_sum_owned_stage_hour':len(eps)*3600/combined_wall,'true_inclusive_end_to_end_wall_s':None,'timing_note':'separate physical+render owned stages only: excludes independent Stage0 planning, wait gaps, human/annotation, and this report; not an inclusive factory or training rate','report_cpu_wall_s':time.monotonic()-started},'episodes':rows,'limitations':['Source gates prove historical local simulation behavior, not new hardware evaluation or real robot performance.','Layout sign bins and joint-space diagnostic differ from AutoData workspace/TCP metrics; not a matched cross-system performance comparison.','Exact duplicate detection is diagnostic for possible freeze, not proof of a broken camera or motion.']}

def run_args(args):
    require(not args.out.exists(),'refusing overwrite')
    out=args.out.resolve()
    require(not any(out.is_relative_to(p.resolve()) for p in (args.stage1_receipt.parent,args.stage1_owner.parent,args.stage2_dir)),'report output may not be inside source evidence')
    if args.hard3_source_proof or args.hard3_source_proof_sha256:
        from bimanual_so101.factory.tasks.supported_three.stage2_admission import load_proof
        require(bool(args.hard3_source_proof and args.hard3_source_proof_sha256),'hard3 proof and SHA both required')
        proof=load_proof(args.hard3_source_proof,args.hard3_source_proof_sha256)
    else: proof=None
    try:
        report=build_report(args.stage1_receipt,args.stage1_owner,args.stage2_dir,robot_usd=args.robot_usd,hard3_proof=proof,decode=not args.container_only)
    except Exception as exc:
        report={'schema_version':SCHEMA,'status':'HOLD_INVALID_OR_INCOMPLETE_EVIDENCE','ok':False,'gpu_touched':False,'error':f'{type(exc).__name__}: {exc}'}
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('episodes','camera')},indent=2,allow_nan=False))
    return 0 if report['ok'] else 4
