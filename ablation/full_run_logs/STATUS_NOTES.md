# MV-REC Full-Run Status Notes

Current authoritative status should be read from:

```powershell
python tools\check_mvrec_full_status.py --mvad-root F:\baseline\MVAD --output-dir F:\baseline\MVREC\ablation\full_run_logs --output F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json
```

`mvrec_ablation_full_status.json` may contain stale returncode `1` rows from the
pre-fix `accimage` import failure. Do not treat those rows as the current
full-run state while the live status reports active PIDs.

The queued continuation readiness is tracked in:

```powershell
python tools\check_mvrec_queue_readiness.py --live-status F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json --output F:\baseline\MVREC\ablation\full_run_logs\mvrec_queue_readiness.json
```

As of the latest live check, the baseline run is active under PID `25548`, with
the old ablation runner PID `16292` still supervising the `baseline/full_mvrec`
sequence. The queue process waits for both to exit before starting
`tools\run_mvrec_ablation_full.py --skip-complete` for the remaining runs.
The checked-in queue script now also runs the final completion audit after
summary, verification, and report rendering; an already-running queue process may
need a manual audit rerun if it was started before that script update.

2026-06-09 22:34 CST live check:

- Teacher weight present: `F:\baseline\MVAD\model\pretrain\resnet34-43635321.pth`
- Baseline training still active under PID `25548`, progress about `34.1/100` epochs.
- Supervising runner PID `16292` is limited to `baseline full_mvrec`.
- Queue PID `44792` is healthy and waiting for PID `25548` / `16292` to finish before launching the remaining six ablations with `--skip-complete`.
- Current completion audit remains `incomplete` only because full 8-run metrics are not all available yet.

2026-06-09 22:38 CST live check:

- Baseline training still active under PID `25548`, progress about `34.7/100` epochs.
- Python process table remains clean: one baseline/full_mvrec runner, one active baseline train, one waiting queue, plus dataloader workers.
- `python -m py_compile` passed for the full status, queue readiness, queue runner, full runner, finalizer, and completion audit scripts.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:40 CST live check:

- Baseline training still active under PID `25548`, progress about `35.0/100` epochs.
- Baseline run directory has fresh `ckpt.pth` and `net.pth`, but no `metric.txt` yet, so the run is not complete.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:42 CST live check:

- Baseline training still active under PID `25548`, progress about `35.3/100` epochs.
- Queue wait log is updating on schedule; latest wait record shows it is still waiting for `25548` and `16292`.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:44 CST live check:

- Baseline training still active under PID `25548`, progress about `35.7/100` epochs.
- Supervising runner PID `16292` and waiting queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:46 CST live check:

- Baseline training still active under PID `25548`, progress about `35.9/100` epochs.
- Queue wait log latest entry is `2026-06-09 22:42:54`, still waiting for `25548` and `16292` as expected.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:49 CST live check:

- Baseline training still active under PID `25548`, progress about `36.3/100` epochs.
- Baseline run directory still has no `metric.txt`; latest checkpoint files were refreshed at `2026-06-09 22:46:10`.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:52 CST live check:

- Baseline training still active under PID `25548`, progress about `36.6/100` epochs.
- Baseline run directory still has no `metric.txt`.
- Queue wait log latest entry is `2026-06-09 22:47:54`, still waiting for `25548` and `16292` as expected.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:53 CST live check:

- Baseline training still active under PID `25548`, progress about `37.0/100` epochs.
- Baseline run directory still has no `metric.txt`; full MVREC and remaining ablations have not started yet.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:56 CST live check:

- Baseline training still active under PID `25548`, progress about `37.4/100` epochs.
- Baseline checkpoint files refreshed at `2026-06-09 22:53:11`; no `metric.txt` yet.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 22:58 CST live check:

- Baseline training still active under PID `25548`, live status about `37.7/100` epochs; log tail reaches about `37.8/100`.
- Baseline run directory still has no `metric.txt`; stale accimage rows for other ablations remain non-authoritative until the queue reruns them.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:01 CST live check:

- Baseline training still active under PID `25548`, live status about `38.0/100` epochs; log tail reaches about `38.1/100`.
- Baseline checkpoint files refreshed at `2026-06-09 23:00:11`; no `metric.txt` yet.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:04 CST live check:

- Baseline training still active under PID `25548`, live status about `38.4/100` epochs; log tail reaches about `38.5/100`.
- Baseline run directory still has no `metric.txt`; runner PID `16292` and queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:07 CST live check:

- Baseline training still active under PID `25548`, live status about `38.8/100` epochs; log tail reaches about `38.9/100`.
- Baseline run directory still has no `metric.txt`; runner PID `16292` and queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:10 CST live check:

- Baseline training still active under PID `25548`, live status about `39.3/100` epochs; log tail reaches about `39.4/100`.
- Baseline checkpoint files refreshed at `2026-06-09 23:07:12`; no `metric.txt` yet.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.
- Final summary/report/audit chain scripts passed `python -m py_compile`.

2026-06-09 23:13 CST live check:

- Baseline training still active under PID `25548`, live status about `39.8/100` epochs; log tail reaches about `39.9/100`.
- Baseline run directory still has no `metric.txt`; runner PID `16292` and queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:16 CST live check:

- Baseline training still active under PID `25548`, live status about `40.1/100` epochs; log tail reaches about `40.2/100`.
- Baseline checkpoint files refreshed at `2026-06-09 23:14:13`; no `metric.txt` yet.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:18 CST live check:

- Baseline training still active under PID `25548`, live status about `40.5/100` epochs; log tail reaches about `40.6/100`.
- Baseline run directory still has no `metric.txt`; runner PID `16292` and queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

2026-06-09 23:21 CST live check:

- Baseline training still active under PID `25548`, live status about `40.9/100` epochs; log tail reaches about `41.0/100`.
- Baseline run directory still has no `metric.txt`; runner PID `16292` and queue PID `44792` remain active.
- Queue readiness remains `pass`; completion audit remains `incomplete` pending full 8-run metrics.

Completion should be claimed only after all of these files exist and pass:

- `ablation\mvrec_ablation_summary.csv`
- `ablation\mvrec_ablation_summary_verify.json` with `status = "pass"`
- `ablation\mvrec_ablation_report.md`
- `ablation\mvrec_completion_audit.json` with `overall_status = "pass"`

2026-06-10 scope change:

- User changed the requested run from the full 8-run 100-epoch flow to a 20-epoch short comparison.
- The old 100-epoch baseline/full runner, active baseline train, and waiting queue were stopped.
- New active command:

```powershell
python tools\run_mvrec_ablation_full.py --mvad-root F:\baseline\MVAD --mode train --keep-going --only baseline full_mvrec --logdir-prefix mvrec_20ep trainer.epoch_full=20 trainer.test_start_epoch=10 trainer.test_per_epoch=10
```

- Active run scope is now baseline + full MV-REC only, 20 epochs each.
- Checkpoint cadence requested by user: every 10 epochs. This is implemented by `trainer.test_per_epoch=10`; expected named checkpoints are `net_10.pth` and `net_20.pth`, with `ckpt.pth` and `net.pth` refreshed every epoch.
- As of 2026-06-10 00:01 CST, baseline 20ep is active at about `3.2/20` epochs under runner PID `15224` and train PID `29168`.
