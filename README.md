# MV-REC: Multi-view Reconstruction Evidence Calibrator

External plug-in for MVAD. MV-REC only replaces MVAS window evidence selection:

`raw correlation top-k` -> `calibrated evidence top-k`

The MVAD teacher encoder, student decoder, loss, optimizer, trainer, evaluator,
anomaly map computation, and input/output feature structure are left unchanged.

## Files

- `model/mvrec_plugin.py`: ReferenceBank, QueryVeil, LoadReferenceCalibration,
  MVRECSelector, EvidenceGate, MVREC_MVAS.
- `model/mvad_mvrec.py`: MVAD registration shim with model name `mvad_mvrec`.
- `configs/mvad/mvad_realiad_mvrec*.py`: full and categorized ablation configs.
- `tools/precompute_mvrec_ref.py`: Real-IAD normal reference precomputation.
- `tools/install_into_mvad.py`: copies shim/configs into an MVAD checkout.
- `tools/mvrec_ablation_matrix.py`: writes the categorized ablation matrix.
- `tools/summarize_mvrec_ablations.py`: parses MVAD logs into class-wise CSV.
- `data_realiad_mv_split.py`: optional dataset shim for separated Real-IAD
  image/json roots.
- `tools/run_mvrec_ablation_smoke.py`: runs categorized one-batch executable
  ablation checks.
- `tools/verify_smoke_evidence.py`: verifies smoke diagnostics match ablation
  semantics.
- `tools/verify_mvrec_skeleton_parity.py`: verifies that plug-in skeleton mode
  is numerically identical to original MVAD MVAS.
- `tools/run_mvrec_ablation_full.py`: sequential full train/test runner.
- `tools/check_mvrec_full_status.py`: live status checker for long full
  ablation runs.
- `tools/audit_mvrec_completion.py`: audits plug-in implementation evidence,
  reference evidence, categorized ablations, and full-run completion status.
- `tools/verify_full_ablation_summary.py`: verifies that the final full
  ablation summary has all expected runs/classes and numeric metrics.

## Install Into MVAD

From `F:\baseline\MVREC`:

```powershell
python tools\install_into_mvad.py --mvad-root F:\baseline\MVAD --mvrec-root F:\baseline\MVREC
```

This copies only:

- `model/mvrec_plugin.py`
- `model/mvad_mvrec.py`
- `data/realiad_mv_split.py`
- `configs/mvad/mvad_realiad_mvrec*.py`

## Precompute Reference

Smoke test:

```powershell
python tools\precompute_mvrec_ref.py --mvad-root F:\baseline\MVAD --image-root F:\realiad\realiad_256 --json-root F:\realiad\realiad_jsons --output F:\baseline\MVREC\refs\realiad_mvrec_ref_smoke.pt --teacher-checkpoint model/pretrain/resnet34-43635321.pth --device cpu --batch-size 1 --max-samples 2
```

Full reference:

```powershell
python tools\precompute_mvrec_ref.py --mvad-root F:\baseline\MVAD --image-root F:\realiad\realiad_256 --json-root F:\realiad\realiad_jsons --output F:\baseline\MVREC\refs\realiad_mvrec_ref.pt --teacher-checkpoint model/pretrain/resnet34-43635321.pth --device cuda --batch-size 32
```

Saved global reference format:

- scale0: `[5, 196, 64]`
- scale1: `[5, 81, 128]`
- scale2: `[5, 36, 256]`

The current full Real-IAD reference has also been copied to
`F:\baseline\MVAD\refs\realiad_mvrec_ref.pt`, which is the path used by the
installed MVAD configs.

## Run

Baseline:

```powershell
python run.py -c configs/mvad/mvad_realiad_split.py -m train
```

Full MV-REC:

```powershell
python run.py -c configs/mvad/mvad_realiad_mvrec.py -m train
```

The copied MV-REC configs use:

- `data.type = "RealIAD_MV_Split"`
- `data.image_root = "F:\realiad\realiad_256"`
- `data.json_root = "F:\realiad\realiad_jsons"`

The split baseline config uses the same data shim but keeps `model.name = "mvad"`.

`use_mvrec=False` in `mvad_mvrec` returns the original MVAD builder and does not
require `mvrec_ref_path`.

## Verified Smoke Checks

The current implementation has been checked with:

- `MVREC_MVAS` forward/backward at all three scales.
- MV-REC skeleton parity against original MVAS at all three scales:
  `ablation/mvrec_skeleton_parity.json` currently passes with max absolute
  difference `0.0`.
- `mvad_mvrec` import/build inside MVAD.
- `use_mvrec=False` fallback: `MVAD / MID_LAYER / MVAS`.
- full `mvad_realiad_mvrec.py` forward on random 5-view input.
- Real-IAD split dataset read from `F:\realiad`.
- one real Real-IAD batch forward/backward through full MV-REC.
- reference precompute smoke output with shapes `[5,196,64]`, `[5,81,128]`,
  `[5,36,256]`.

## Categorized Ablations

The current proof artifacts are indexed in:

```text
ablation\MVREC_EVIDENCE_INDEX.md
```

The completion audit includes a `no_forbidden_integration` section checking that
MV-REC has not entered MVAD trainer, loss, optimizer, original `model/mvad.py`,
`util/metric.py`, or `run.py`.

Generate the matrix:

```powershell
python tools\mvrec_ablation_matrix.py --output-dir ablation
```

Run executable smoke proof:

```powershell
python tools\run_mvrec_ablation_smoke.py --mvad-root F:\baseline\MVAD --output-dir ablation --device cuda --train-batches 1
python tools\render_smoke_report.py --input ablation\mvrec_ablation_smoke.csv --output ablation\mvrec_ablation_smoke_report.md
python tools\verify_smoke_evidence.py --input ablation\mvrec_ablation_smoke.csv --output ablation\mvrec_ablation_smoke_verify.json
```

Verify that the plug-in skeleton preserves original MVAS behavior when all
calibration switches are off:

```powershell
python tools\verify_mvrec_skeleton_parity.py --mvad-root F:\baseline\MVAD --output ablation\mvrec_skeleton_parity.json
```

Verify that the MVREC source files match the installed MVAD copies:

```powershell
python tools\check_mvrec_install_sync.py --mvrec-root F:\baseline\MVREC --mvad-root F:\baseline\MVAD --output ablation\mvrec_install_sync.json
```

Verify the `use_mvrec` / reference-bank contract:

```powershell
python tools\verify_mvrec_reference_contract.py --mvad-root F:\baseline\MVAD --output ablation\mvrec_reference_contract.json
```

Verify runtime diagnostics keys and shapes:

```powershell
python tools\verify_mvrec_diagnostics.py --mvad-root F:\baseline\MVAD --output ablation\mvrec_diagnostics_verify.json
```

Run a bounded metric proof on a balanced audiojack OK/NG subset:

```powershell
python tools\run_mvrec_limited_metrics.py --mvad-root F:\baseline\MVAD --output-dir F:\baseline\MVREC\ablation --device cuda --test-batches 2 --balanced-anomaly
python tools\render_limited_metric_report.py --input ablation\mvrec_limited_metrics.csv --output ablation\mvrec_limited_metric_report.md
```

Run bounded class-wise ablation metrics for all 8 categories on 3 classes:

```powershell
python tools\run_mvrec_limited_metrics.py --mvad-root F:\baseline\MVAD --output-dir F:\baseline\MVREC\ablation\limited_3class --device cuda --test-batches 6 --balanced-anomaly --classes audiojack pcb zipper
python tools\render_limited_metric_report.py --input ablation\limited_3class\mvrec_limited_metrics.csv --output ablation\limited_3class\mvrec_limited_metric_report.md
python tools\verify_limited_metrics.py --input ablation\limited_3class\mvrec_limited_metrics.csv --output ablation\limited_3class\mvrec_limited_metrics_verify.json --classes audiojack pcb zipper
```

Categories:

- baseline: original MVAD.
- control: plug-in skeleton with all calibration off.
- target_query_calibration: QueryVeil only.
- support_load_calibration: load-only support penalty.
- support_reference_calibration: reference-deviation-only support penalty.
- joint_load_reference_calibration: LRC.
- context_injection_calibration: EvidenceGate only.
- full: QueryVeil + LRC + EvidenceGate.

Summarize class-wise metrics:

```powershell
python tools\summarize_mvrec_ablations.py --runs-root ablation\full_run_logs --output ablation\mvrec_ablation_summary.csv
```

Sequential full ablation runner:

```powershell
python tools\run_mvrec_ablation_full.py --mvad-root F:\baseline\MVAD --mode train --keep-going --skip-complete
```

This is a long 8-run training job. Check live status without interrupting it:

```powershell
python tools\check_mvrec_full_status.py --mvad-root F:\baseline\MVAD --output-dir F:\baseline\MVREC\ablation\full_run_logs --output F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json
```

For the active long run, use `ablation\full_run_logs\mvrec_full_live_status.json`
as the authoritative status file. `ablation\full_run_logs\STATUS_NOTES.md`
explains stale pre-fix failure rows that may still appear in
`mvrec_ablation_full_status.json`.

Check whether the queued continuation is ready to fill the remaining ablations:

```powershell
python tools\check_mvrec_queue_readiness.py --live-status F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json --output F:\baseline\MVREC\ablation\full_run_logs\mvrec_queue_readiness.json
```

If a partial long run is already active, queue the remaining runs without
interrupting it. The queue script also runs summary, verification, report
rendering, and completion audit after the full ablation runner exits:

```powershell
python tools\queue_mvrec_remaining.py --mvrec-root F:\baseline\MVREC --mvad-root F:\baseline\MVAD --output-dir F:\baseline\MVREC\ablation\full_run_logs --mode train
```

After the full train/test jobs finish, run the final evidence collection:

```powershell
python tools\finalize_mvrec_ablation.py --mvrec-root F:\baseline\MVREC --mvad-root F:\baseline\MVAD
```

This refreshes live status, checks queue readiness, summarizes metrics, verifies
full 8-run coverage, renders the Markdown report, and runs the completion audit.

Equivalent manual steps are:

```powershell
python tools\summarize_mvrec_ablations.py --runs-root F:\baseline\MVREC\ablation\full_run_logs --output ablation\mvrec_ablation_summary.csv
python tools\verify_full_ablation_summary.py --input ablation\mvrec_ablation_summary.csv --output ablation\mvrec_ablation_summary_verify.json
python tools\render_ablation_report.py --summary ablation\mvrec_ablation_summary.csv --output ablation\mvrec_ablation_report.md
python tools\audit_mvrec_completion.py --mvrec-root F:\baseline\MVREC --mvad-root F:\baseline\MVAD --output ablation\mvrec_completion_audit.json --markdown-output ablation\mvrec_completion_audit.md
```

Expected status before the long 8-run job finishes is `incomplete`: source,
configs, reference, skeleton parity, smoke evidence, and limited 3-class metrics
should pass, while full 8-run ablation metrics remain incomplete.

MVAD command-line overrides now support nested dict/Namespace paths such as:

```powershell
python run.py -c configs/mvad/mvad_realiad_mvrec.py -m train model.kwargs.mvrec.lambda_lrc=0.25
```
