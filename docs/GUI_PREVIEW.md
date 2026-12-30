# Graphical preview: see your environment and demonstrations

Two different views are available for this workflow. Neither changes the expert, simulation guards, certificates, or dataset.

## 1. Watch a recorded demonstration in three synchronized camera views

After [generating one demo](TASKS_AND_DEMO_WORKFLOW.md#4-render-the-certified-demonstration-and-open-the-videos-gpu), use the local desktop browser viewer instead of opening three unrelated video players. It checks actual MP4 video dimensions, frame rates, frame counts and SHA-256 hashes first, then opens a local HTML file with overview, left wrist and right wrist views, common Play/Pause, scrub bar and playback speed.

From the repository root, with FFprobe installed:

```bash
python scripts/preview_demo.py \
  --dataset-dir "$S2/dataset/lerobot_v3_dataset" \
  --out "$RUN/preview.html"
```

Use a fresh `--out` outside the dataset. It opens in your local browser; if running through SSH, add `--no-open`, then open the HTML file on the desktop holding the footage. The HTML references local file URIs and does not copy videos or contact the network. Select a different exported file with `--chunk 0 --clip 1`; this identifies matching camera file indices, not necessarily a complete episode in a packed dataset. `--check` only reports metadata and hashes, without opening or writing a GUI.

For a separately recorded **diagnostic-only** visual replay directory containing `overview.mp4`, `left_wrist.mp4`, and `right_wrist.mp4`:

```bash
python scripts/preview_demo.py --video-dir "$VISUAL_DIAGNOSTIC_DIR" \
  --out outputs/diagnostic_preview.html
```

This mode labels the footage diagnostic only: it is not a Stage 2 export or training dataset.

**Verified:** the viewer passed CPU tests with actual previously accepted 1,476-frame native three-camera stack data and separate 1,830-frame same-color diagnostic clips. CPU-only Chrome loaded the actual native dataset duration (73.8 s) and decoded all three diagnostic camera streams at 480×480 for 91.5 s with no video error. This is playback of real native OVRTX recordings, not an animated schematic or a live simulator. No GPU computation is required for the helper; ordinary local browser video decoding applies.

## 2. Inspect the actual native static scene in a Newton RTX window

The installed Isaac Lab 3.1 includes a kitless Newton GL visualizer with an OVRTX window mode (`newton_rtx`). A separately bounded [static native preview script](../scripts/preview_native_scene.py) builds the same canonical native rigid scene, creates the GUI viewport, disables object picking, and updates the renderer without expert or policy commands. It is intended for inspecting camera locations and geometry, not for running a physical demonstration or editing the scene interactively.

**Verified native handover inspector (Linux/X11, RTX 5090).** Seed 991100 selects the actual normal ScheduleGen case: folded-home arms, sampled red cube, four active tabletop distractors, and one inactive object on an isolated storage pad. The workspace-only default uses native USD render visibility to hide only the inactive slot and its pad, retaining their physical collisions and pose. Native readback verifies the 12 initial joint states and all six object poses/velocities. The separate 1440×1080 desktop perspective shows the whole tabletop without changing any original policy camera. Use `--show-storage` to inspect the full authored scene including inactive storage.

This inspector initializes the pre-settle environment; it does not step physics, run an expert, perform teleoperation, certify a physical demonstration or generate data. The default seed 991100 and `--seed` select valid CPU-accepted camera-ready normal handover cases using the canonical workspace/clutter sampler. It fails if no accepted CPU case exists. Concurrent stack, same-color sorting and the centered-forward loaded box have separately verified exact-source static inspection routes below. Only cloth still lacks actual native static reset/camera qualification; do not substitute a generic authored layout.

The default window hides the sidebar for an unobstructed native scene and captures the native full-scene framebuffer directly. Press H to toggle the built-in Controls panel, or use `--show-controls` to start with the original sidebar. Use the native Controls panel: scroll to move closer/farther, Ctrl+scroll for FOV zoom, middle-drag to orbit, Shift+middle-drag to pan, WASD/QE to move, F to frame the model. The Camera Source dropdown can show the existing sensor images. Object picking is disabled. These are camera/renderer controls, not robot teleoperation.

Use the same simulator Python and licensed asset paths from [workflow Step 3](TASKS_AND_DEMO_WORKFLOW.md#3-physically-certify-one-demonstration-gpu-simulation). On the native Linux desktop:

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
"$SIM_PY" scripts/preview_native_scene.py --task cube_handover_v1 \
  "${assets[@]}"
```

The default is a CPU-only configured-layout and launch-configuration check. When your GPU is idle, a bounded static inspection can use the explicitly armed command below. It keeps the same exclusive owner lock, separate bounded output receipt, host and GPU caps and cleanup. Close the window to finish, or wait for the bounded timeout.

```bash
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/preview_native_scene.py \
  --task cube_handover_v1 --seed 991100 "${assets[@]}" \
  --wall-s 120 --display-seconds 20 --max-total-vram-mib 16384 \
  --out outputs/my_static_viewer_first --execute --explicit-go
```

The native live proof requires an X11 DISPLAY and xwininfo; a Wayland-only session without X11 is not admitted. Adjust the cap to your verified hardware, not beyond its budget. The optional explicit `--max-idle-vram-mib 5120` is for a reviewed desktop graphics reservation only; do not use it to admit another compute process. This diagnostic only initializes the configured joint/object states, records no simulator dataset or expert actions, and does not advance physics or settle objects. The owner pass confirms the graphical inspector only, not physical performance. Your output includes a real native framebuffer, linked verification receipts and `configured_layout_evidence.json` with actual pose readback.

### Inspect original policy cameras before running an expert

For the qualified handover reset, the CPU plan lists the three actual original sensor prim paths, 480×480 resolution, local offsets and optical settings (focal length, aperture, clipping). The independent desktop perspective remains 1440×1080. No policy camera configuration is changed.

Add `--capture-sensors` to the static preview command to save the unedited native `overview.ppm`, `left_wrist.ppm` and `right_wrist.ppm` from the same initial reset, along with each actual world pose, intrinsics, frame counter and hash in `sensor_capture_evidence.json`. Add `--view overview`, `--view left_wrist` or `--view right_wrist` to select that original native sensor after capturing the perspective and all three sensors. The native Camera Source dropdown (H opens controls) allows live selection during inspection; scene-sensor navigation can temporarily move the preview instance's camera, so the exact original snapshots are taken first. This cannot modify project camera configuration or training footage. Do not use such edited preview camera views as learning data.

**Actual native verification:** on 30 December 2026, seed 991100 with `--capture-sensors --view left_wrist` produced all three distinct, original 480×480 RGB frames and the 1440×1080 full perspective; each camera image was visually inspected. Native readback confirmed unchanged initial robot/object states, original camera poses and intrinsic matrices at capture, then verified left-wrist camera source identity without a camera pose change at selection. The owner completed 487 render updates, zero physics steps and clean process/lock release. Sensor receipt SHA-256 `cbc54f75316c273a1f22d427d67150ed9b6105cdc1d0aadb52a48bb8770fe1b5`; owner receipt `3e719fb58040ac866b8dff068b1e9b3065c55036b48ec2c3a24cd8fa37a4d5bd`. These are one exact native static scene proof, not a demonstration, physical success result or generalization claim. For other task-specific source inspection see the next subsection.

### Inspect reviewed concurrent-stack or same-color sorting source layouts

Two exact, separately reviewed native task sources have verified native static inspection. These are not generic seed-generation or expert modes: provide the original authorized local plan bundle and its reviewed manifest, which are not bundled in the repo.

| Task ID | Source seed | Required plan manifest SHA-256 |
|---|---:|---|
| `cooperative_stack_bimanual_v1` | 991050 | `731f3bdf00a9057cb26b929870f1cb1fe6459865bde80061f7fc72db28bef55e` |
| `multicolor_cube_sort_v1` | 996800 | `9f545e6133ac12ce83d9275062353e2ef3cb0e2006c830dbcb5cbe3b291dfc0f` |

For example, adapt the normal static inspector CPU or explicit owned-GPU command above by using `--task cooperative_stack_bimanual_v1 --seed 991050 --plan-bundle-dir "$REVIEWED_STACK_BUNDLE" --expected-bundle-manifest-sha256 731f3bdf00a9057cb26b929870f1cb1fe6459865bde80061f7fc72db28bef55e --capture-sensors`. For sorting use the second row's exact task, seed, authorized bundle and hash. All actual source object poses and original scene configuration are verified, with no expert commands. These previews show authored initial tabletop poses: the actual Stage 1 temporarily raises objects 15 mm for physical contact-clearing reset and settles them; this static pre-settle inspector does **not** do that physical settle. Sorting also verifies the actual native same-color shaders before rendering. No artificial storage pad or extra distractors are introduced.

**Actual native verification:** both sources displayed the original 1440×1080 clean perspective and three distinct 480×480 RGB camera snapshots; all four views from each were visually inspected. Exact object, robot and camera state readback passed, including native same-color shader assignment on sorting. No physical steps or expert actions were taken.

| Exact source | Render updates | Owner receipt SHA-256 |
|---|---:|---|
| Stack 991050 | 408 | `a85c1c03e4e39ae4bb75e4cc48d82c1368fb263338ccf28c32806205d498adf8` |
| Sorting 996800 | 408 | `981b91845effc657757c2e75b7cc00301c2a9e116a927f51ebba4d49ba88d865` |

Use only the reviewed source identities; no arbitrary seeds, physical success claim, or new dataset. Centered-forward loaded-box inspection is also source-specific; cloth remains unqualified.

## 3. Run one real guarded handover in a native window

The [moving GUI diagnostic](../scripts/preview_live_handover.py) performs real native OVPhysX simulation under the original guarded expert commands, not pose replay. It requires a previously successful, standard **N1 cat1_normal cube-handover Stage 1** local owner receipt and complete source/dual-asset files. First follow [Step 3A](TASKS_AND_DEMO_WORKFLOW.md#3-physically-certify-one-demonstration-gpu-simulation) and check the native owner passed and one trajectory was accepted. This is a source-bound repeat: arbitrary seeds without a certified source, other task families, teleoperation, policy rollout and general interactive live editing are not qualified.

**Verified on Linux/X11 and RTX 5090:** seed 972100 completed all 831 guarded control ticks (60 Hz physics, 20 Hz control), with no extra physics steps introduced by the viewport. Strict and relaxed native physical success were both true (one accepted attempt); its measured certificate was byte-identical to the previously certified source. The moving window rendered at the intended real-time pace, with real measured joint movement and five distinct native framebuffer screenshots. This is one simulator trajectory, not a general success-rate estimate.

Use your own local Stage 1 output, simulator Python and unchanged licensed assets. Keep the source run and dependencies at their original paths. From the repository root, with variables established by Step 3:

```bash
OWNER="$RUN/s1/owner_receipt.json"
OWNER_SHA=$(sha256sum "$OWNER" | cut -d' ' -f1)
GUI_OUT="$RUN/live_gui"
GUI_PLAN_LOG="$RUN/live_gui_plan.log"
GUI_PLAN="$RUN/live_gui_plan.json"
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" "$SIM_PY" scripts/preview_live_handover.py \
  --stage1-owner "$OWNER" --stage1-owner-sha "$OWNER_SHA" \
  --out "$GUI_OUT" > "$GUI_PLAN_LOG"

# The native CPU runtime may print an initialization banner before JSON.
"$SIM_PY" -c 'import json,sys; s=open(sys.argv[1]).read(); d=json.loads(s[s.index("{"):]); assert d["viewport_cpu"]["physics_unchanged"] is True; print(json.dumps(d, indent=2))' "$GUI_PLAN_LOG" > "$GUI_PLAN"
cat "$GUI_PLAN"
```

Check the source identity, exact plan and hardware reservations before arming (default max idle 4096 MiB, hard peak 24,576 MiB, 24 GiB available host RAM at admission, 20 GiB hard minimum, 300 s wall). The fixed cap was qualified on a 32 GiB RTX 5090, not smaller devices. The only alternative idle reservation is explicit `--idle-mib 5120`, for a reviewed desktop graphics reservation without another compute process; specify it at both plan and launch if applicable. Do not bypass resource guards. Use fresh output/plan paths.

```bash
GUI_PLAN_SHA=$(sha256sum "$GUI_PLAN" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" scripts/preview_live_handover.py \
  --stage1-owner "$OWNER" --stage1-owner-sha "$OWNER_SHA" \
  --out "$GUI_OUT" --approval "$GUI_PLAN" --approval-sha "$GUI_PLAN_SHA" \
  --execute --explicit-go
```

The window must be a genuine mapped X11 Newton RTX viewport (requires `DISPLAY` and `xwininfo`). Picking is disabled; keep the window open for the full trial. If closed, a native guard triggers or proof is incomplete, the diagnostic must not be reported as a pass. Check `GUI_OUT/owner_receipt.json` for pass/exit0 and cleanup, `worker_receipt.json`, and `moving_window_evidence.json` for control counts and framebuffer hashes (evidence files remain local).

**Choose the appropriate route:** the static inspector does not step physics; the moving diagnostic reruns one previously certified source in a real native window; the ordinary headless pipeline generates and certifies trajectories, then renders all three training cameras in Stage 2; the recorded viewer displays those videos afterward. The moving GUI produces diagnostic evidence only, not an export-certified dataset. For Stage 2 use the original standard headless owner/certificate, not the GUI diagnostic record. No live moving qualification is claimed for stack, sorting, cloth or loaded box.

### Inspect the exact centered-forward loaded-box source

The [centered-forward loaded-box task](HANDLED_BOX_SOURCE.md) has its own exact authorized local source bundle and static inspector (`scripts/preview_handled_box_source.py`). The actual native static run passed 550 render updates with zero physical steps, all twenty independent loose pieces visible, the full clean perspective and three original 480×480 camera snapshots. The exact local source static owner receipt is `54d9a706a7acacb83d871bf079095619bfe4bc4553fab414de8685a7739ae788`. Use the source guide for exact bundle preparation and CPU preflight before explicit native inspection. The separate physical headless expert and three-camera recording passed one source episode (843 frames); it is not a moving GUI qualification or arbitrary-seed generalization. Only cloth remains unproven for actual static inspection.
