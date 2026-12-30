#!/usr/bin/env python3
"""Create and open a local three-camera HTML viewer of recorded demo footage."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess
import webbrowser

CAMERAS = ("overview", "left_wrist", "right_wrist")

def check_video(path):
    path = path.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise ValueError(f"Not an MP4 file: {path}")
    raw = subprocess.run(["ffprobe", "-v", "error", "-count_frames",
        "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames,codec_name",
        "-of", "json", str(path)], check=True, capture_output=True, text=True, timeout=120)
    streams = json.loads(raw.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError("Exactly one selected video stream required")
    st = streams[0]
    if min(int(st["width"]), int(st["height"]), int(st["nb_read_frames"])) <= 0 or st["avg_frame_rate"] == "0/0":
        raise ValueError("Invalid video frame contract")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, **st}

def collect(dataset_dir=None, video_dir=None, chunk=0, clip=0):
    if (dataset_dir is None) == (video_dir is None) or min(chunk, clip) < 0:
        raise ValueError("Select one dataset or diagnostic video directory; nonnegative chunk/clip")
    if dataset_dir is not None:
        root = Path(dataset_dir).resolve(strict=True)
        footage = {c: root / "videos" / f"observation.images.{c}" /
                   f"chunk-{chunk:03d}" / f"file-{clip:03d}.mp4" for c in CAMERAS}
        scope = "Recorded dataset clips (same chunk/file index, not an episode assertion)"
    else:
        root = Path(video_dir).resolve(strict=True)
        footage = {c: root / f"{c}.mp4" for c in CAMERAS}
        scope = "Diagnostic recorded-state replay; not dataset or certification"
    if any(not p.resolve(strict=True).is_relative_to(root) for p in footage.values()):
        raise ValueError("Video path escaped selected root")
    records = {c: check_video(p) for c, p in footage.items()}
    keys = ("width", "height", "avg_frame_rate", "nb_read_frames")
    if len({tuple(r[k] for k in keys) for r in records.values()}) != 1:
        raise ValueError("Camera dimension, frame-rate or frame-count mismatch")
    return {"scope": scope, "source_kind": "dataset_clips" if dataset_dir is not None else "diagnostic_video",
            "cameras": records, "no_physics_or_motion": True}

STYLE = """body{font:16px system-ui;margin:0;background:#10151d;color:#e6edf5}
main{max-width:1400px;margin:auto;padding:24px}h1{margin:0 0 8px}p{color:#aebbd0}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:12px}.grid article:first-child{grid-row:span 2}
article{background:#1e2734;padding:10px;border-radius:10px}video{display:block;width:100%;background:black}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:18px 0}button,select{padding:8px;border:1px solid #63788f;border-radius:5px;background:#26384a;color:white}input{flex:1}
@media(max-width:760px){.grid{grid-template-columns:1fr}.grid article:first-child{grid-row:auto}}"""
JS = """const vs=[...document.querySelectorAll('video')], master=vs[0], seek=document.querySelector('#seek'), clock=document.querySelector('#clock');
function sync(force=false){for (const v of vs.slice(1)){if(force||Math.abs(v.currentTime-master.currentTime)>.12)v.currentTime=master.currentTime;}}
function show(){if(Number.isFinite(master.duration)){seek.max=master.duration;seek.value=master.currentTime;clock.textContent=master.currentTime.toFixed(1)+' / '+master.duration.toFixed(1)+' s';}}
document.querySelector('#play').onclick=()=>{sync(true);Promise.all(vs.map(v=>v.play())).catch(e=>{vs.forEach(v=>v.pause());document.querySelector('#status').textContent='Playback unavailable: '+e.message;});};
document.querySelector('#pause').onclick=()=>vs.forEach(v=>v.pause());
document.querySelector('#speed').onchange=e=>vs.forEach(v=>v.playbackRate=Number(e.target.value));
seek.oninput=()=>{master.currentTime=Number(seek.value);sync(true);show();};
master.addEventListener('timeupdate',()=>{sync();show();});master.addEventListener('loadedmetadata',show);
master.addEventListener('ended',()=>vs.forEach(v=>v.pause()));
vs.forEach(v=>v.addEventListener('error',()=>document.querySelector('#status').textContent='A local video could not be decoded by this browser. Open the MP4 directly in your desktop player.'));"""
def make_html(report):
    rows = "".join(f'<article><strong>{html.escape(c.replace("_", " ").title())}</strong>'
                   f'<video playsinline muted preload="metadata" src="{html.escape(Path(report["cameras"][c]["path"]).as_uri(), quote=True)}"></video></article>'
                   for c in CAMERAS)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SO-101 recorded camera preview</title><style>{STYLE}</style><main><h1>SO-101 camera preview</h1><p>{html.escape(report['scope'])}. Local recorded footage only. No live simulator, control or certification.</p><div class="controls"><button id="play">Play all</button><button id="pause">Pause</button><input aria-label="Scrub all cameras" id="seek" type="range" min="0" max="1" step="0.05" value="0"><span id="clock">Loading</span><label>Speed <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></label></div><p id="status" role="status"></p><div class="grid">{rows}</div></main><script>{JS}</script></html>"""

def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-dir", type=Path, help="LeRobot v3 dataset directory")
    src.add_argument("--video-dir", type=Path, help="Diagnostic directory with overview/left_wrist/right_wrist.mp4")
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--clip", type=int, default=0)
    p.add_argument("--out", type=Path, help="Fresh HTML file outside source data")
    p.add_argument("--check", action="store_true", help="Read-only ffprobe+hash check; no GUI or writes")
    p.add_argument("--no-open", action="store_true", help="Create HTML without opening browser")
    a = p.parse_args()
    report = collect(a.dataset_dir, a.video_dir, a.chunk, a.clip)
    if a.check:
        print(json.dumps(report, indent=2)); return 0
    if a.out is None or a.out.suffix.lower() != ".html":
        p.error("Use --out <fresh preview.html> or --check")
    out = a.out.resolve()
    source_root = (a.dataset_dir or a.video_dir).resolve()
    if out.is_relative_to(source_root):
        p.error("Preview HTML must remain outside immutable source footage")
    with out.open("x", encoding="utf-8") as f:
        f.write(make_html(report))
    print(out.as_uri())
    if not a.no_open and not webbrowser.open(out.as_uri()):
        print("Open the file URI above in your local desktop browser.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
