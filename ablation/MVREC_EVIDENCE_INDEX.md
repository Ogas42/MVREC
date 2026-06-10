# MV-REC Evidence Index

This file maps each acceptance requirement to the current proof artifact.

## Implementation

- Plugin source: `model/mvrec_plugin.py`
- MVAD opt-in shim: `model/mvad_mvrec.py`
- Installed MVAD copies:
  - `F:\baseline\MVAD\model\mvrec_plugin.py`
  - `F:\baseline\MVAD\model\mvad_mvrec.py`
  - `F:\baseline\MVAD\data\realiad_mv_split.py`
  - `F:\baseline\MVAD\configs\mvad\mvad_realiad_mvrec*.py`
- Install sync verifier:
  - `tools\check_mvrec_install_sync.py`
  - `ablation\mvrec_install_sync.json`
- Reference contract verifier:
  - `tools\verify_mvrec_reference_contract.py`
  - `ablation\mvrec_reference_contract.json`
- Completion audit:
  - `ablation\mvrec_completion_audit.json`
  - `ablation\mvrec_completion_audit.md`

Current implementation sections in the audit are expected to be `pass`:

- source
- no_forbidden_integration
- configs
- reference
- queue_readiness

The `no_forbidden_integration` audit confirms that MV-REC markers do not appear
in MVAD's trainer, loss, optimizer, `util/metric.py`, original `model/mvad.py`,
or `run.py`, preserving the original training/evaluation/anomaly-map surfaces.

## Baseline Preservation

- Skeleton parity verifier:
  - `tools\verify_mvrec_skeleton_parity.py`
  - `ablation\mvrec_skeleton_parity.json`
- Current result: `pass`, all three scales have `max_abs_diff = 0.0`.

This proves MV-REC skeleton mode, with all calibration switches off, preserves
the original MVAD MVAS output numerically.

## Runtime Diagnostics

- Diagnostics verifier:
  - `tools\verify_mvrec_diagnostics.py`
  - `ablation\mvrec_diagnostics_verify.json`
- Current result: `pass`.
- Verified diagnostics:
  - target_dev
  - adaptive_mask
  - query_mask
  - support_dev
  - load
  - overuse
  - score_raw
  - score_calibrated
  - topk_index
  - gate

The verifier checks all three MVAS scales and expected tensor shapes.

## Reference Bank

- Full reference file:
  - `F:\baseline\MVREC\refs\realiad_mvrec_ref.pt`
  - `F:\baseline\MVAD\refs\realiad_mvrec_ref.pt`
- Full precompute log:
  - `F:\baseline\MVREC\refs\precompute_full.log`
- Expected shapes:
  - scale0: `[5, 196, 64]`
  - scale1: `[5, 81, 128]`
  - scale2: `[5, 36, 256]`
- Current evidence: precompute processed `7293/7293` normal samples.

## Categorized Ablations

- Ablation matrix:
  - `ablation\mvrec_ablation_matrix.csv`
  - `ablation\mvrec_ablation_matrix.json`
- Categories:
  - baseline
  - plugin_skeleton
  - query_veil
  - load_only
  - refdev_only
  - lrc
  - gate
  - full_mvrec

## Executable Smoke Evidence

- Smoke rows:
  - `ablation\mvrec_ablation_smoke.csv`
  - `ablation\mvrec_ablation_smoke.json`
- Smoke report:
  - `ablation\mvrec_ablation_smoke_report.md`
- Smoke verifier:
  - `ablation\mvrec_ablation_smoke_verify.json`
- Current result: `pass`.

## Bounded Class-Wise Metric Evidence

- Limited 3-class metrics:
  - `ablation\limited_3class\mvrec_limited_metrics.csv`
  - `ablation\limited_3class\mvrec_limited_metrics_verify.json`
- Classes:
  - audiojack
  - pcb
  - zipper
- Current result: `pass`, `24/24` expected rows.

## Full 8-Run Evidence

Authoritative live status:

- `ablation\full_run_logs\mvrec_full_live_status.json`
- `ablation\full_run_logs\mvrec_full_live_status.csv`

Queue readiness:

- `ablation\full_run_logs\mvrec_queue_readiness.json`
- Current result: `pass`.

Stale-status note:

- `ablation\full_run_logs\STATUS_NOTES.md`

Final required artifacts:

- `ablation\mvrec_ablation_summary.csv`
- `ablation\mvrec_ablation_summary_verify.json` with `status = "pass"`
- `ablation\mvrec_ablation_report.md`
- `ablation\mvrec_completion_audit.json` with `overall_status = "pass"`

One-shot finalization command after all runs complete:

```powershell
python tools\finalize_mvrec_ablation.py --mvrec-root F:\baseline\MVREC --mvad-root F:\baseline\MVAD
```

Current state: incomplete until all eight full runs have final metrics and the
full summary verifier passes.
