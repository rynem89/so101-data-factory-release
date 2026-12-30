# Supported three-cube Stage2 external source proof

> **Private historical development record.** Only the five approved families in [REVIEW_STATUS.md](../REVIEW_STATUS.md) are the presented catalogue. Other task IDs, recipes and results below are internal diagnostics, not offered tasks or release claims.

This is a source-only CPU-tested portability patch. It carries no demo, dataset, robot USD, model, source receipt or private reference path. No simulation success is claimed from these tests. The merged candidate's Stage1 scope restrictions remain intact; prepare and physically qualify the distinct task using the independently reviewed native Stage1 candidate first. Then review *actual* owner/receipt/source/plan bytes. Do not create a proof from a synthetic or incomplete run.
Private local JSON, outside the public source tree:
```json
{
 "schema": "supported_three_source_proof_v1",
 "receipt": "/absolute/local/source/outputs/run/stage1_cert/stage1_cert_receipt.json",
 "receipt_sha256": "<actual reviewed SHA256>",
 "owner": "/absolute/local/source/outputs/run/owner_receipt.json",
 "owner_sha256": "<actual reviewed SHA256>",
 "source_manifest": "/absolute/local/source/source_seal.json",
 "source_manifest_sha256": "<actual reviewed SHA256>",
 "plan_bundle_dir": "/absolute/local/source/outputs/plan",
 "plan_bundle_manifest_sha256": "<actual canonical plan manifest digest>"
}
```
The independently reviewed seal JSON must contain a `files` mapping of root-relative regular files to SHA-256, covering all executable source and config, seed split rules and complete actual CPU plan bundle. Its parent is the native Stage1 source root. No symlinks, traversal or wildcard source discovery. The receipt and owner must be native siblings in the actual run's source root, all attempted planned seeds recorded, exact accepted-only ledger/certified rows. No DART, original complete native guard/reset/strict flags, actual owner release and resource caps, original genuine three measured boundary/suffix and 60Hz support trace checks, exact plan-prefix and measured reset pose parity, causal previous applied action/state verification. The existing generic source/owner/asset validation remains mandatory; a JSON file mentioning hashes alone is not a physical receipt. These are local provenance checks, not a cryptographically signed attestation of an untrusted third-party execution.
Pass the private **proof path and independently reviewed exact byte digest** to native Stage2 (in addition to existing explicit Stage1 receipt + SHA, owner, licensed dual-assets, job/renderer/H480/N1 arguments):
```sh
python -B scripts/run_two_stage_factory.py --mode stage2_only \
 --task cooperative_stack_bimanual_supported_v0 \
 --stage1-receipt <receipt> --expected-stage1-receipt-sha256 <receipt-sha> \
 --stage1-owner-receipt <owner> \
 --supported-source-proof <external-proof> \
 --expected-supported-source-proof-sha256 <proof-sha> \
 <remaining-native-reviewed-dual-asset-and-job-arguments>
```
Omit `--execute --explicit-go` for CPU dry run. Proof SHA is included in the new Stage2 run-request and worker spec; exact proof bytes, native source and physical evidence rechecked by the owner, worker and renderer. Existing 480x480 OVRTX pathtraced N1 rendering and complete video hash/ffprobe checks required. Only actual Stage2 payload validation may establish export.
CPU unit tests can run without licensed private evidence. For optional historical external-fixture integration tests explicitly set `SO101_HARD3_TEST_PROOF`, `SO101_HARD3_TEST_PROOF_SHA`, and `SO101_HARD3_TEST_ASSET_ROOT` to independently reviewed local fixtures. Never bundle them. This patch does not license the repository or approve asset/data publication.
