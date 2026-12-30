# Current qualification and release status

**Draft, not approved for public distribution.** Native results are simulation only. The reference is Isaac Lab 3.1.0, Newton 1.9.0, OVPhysX + OVRTX, stock dual SO-101. External licensed robot geometry, native runtime, model bases, data and checkpoints are not included in the source. No physical-robot performance is claimed.

| Task | Current verified scope |
|---|---|
| Cube handover | Native expert, standard causal LeRobot export, static and moving GUI. Fresh normal 10/10, 8,242 rows. |
| Concurrent three-cube stack | One nominal and one corrected randomized native source exported; exact static perspective and native cameras verified. |
| Same-color sorting | Two exact independently verified supported-relay sources, 3,629 exported rows; static native camera inspection verified. |
| Loaded-box transfer | Exact centered-forward source, native 1/1 and standard three-camera 843-row export; exact static GUI proof. |
| Cloth folding | HOLD. Exploratory source and CPU work only; no native complete certified fold/export. |

See [task workflow](docs/TASKS_AND_DEMO_WORKFLOW.md), [GUI preview](docs/GUI_PREVIEW.md), [hardware and throughput](docs/HARDWARE_AND_PERFORMANCE.md), [exact benchmark reproducibility](docs/REPRODUCIBILITY.md), [evaluation definitions](docs/EVALUATION_AND_RESULTS.md) and source-specific task guides. The three learned-policy results are frozen same-task simulation references; they do not show general task transfer.

The owner selected [Apache 2.0](LICENSE) for original code, documentation and configuration files. The release-only legacy cloth exclusion has been independently reviewed. Public release remains held pending explicit owner publication approval, third-party asset/data/weight rights review, independent external native setup validation, and independent review of this draft’s native performance telemetry exclusion. Native software benchmark timing and utilization fields are withheld from the accuracy-only derived records and hardware profile metadata; actual source receipt hashes are preserved, original records remain private, and local benchmarking still requires the applicable vendor terms. This draft is private, not an authorized redistribution. The intended private review package consists of [source](https://github.com/rynem89/so101-data-factory-release), [causal12 data](https://huggingface.co/datasets/rynem8/so101-newton-clean100-causal12), and [Cosmos EMA adapter](https://huggingface.co/rynem8/so101-newton-cosmos3-edge-clean100-r32-ema); verify actual staging and access separately. ACT/Diffusion weights are held outside this release scope. Private artifact staging does not authorize public redistribution. The legacy prototype is excluded from this release-only candidate. Compatibility metadata prevents its CPU planning, native scene, and export; original private implementation/evidence are retained separately. Current clean-room cloth research remains native HOLD. No raw licensed assets, model/data payloads or prior Git history are in this draft.

[Asset and license requirements](docs/ASSETS_AND_LICENSES.md) · [Publication hold checklist](PUBLICATION_CHECKLIST.md)
