Set-Location -LiteralPath "F:\baseline\MVREC"
python tools\run_mvrec_ablation_full.py `
  --mvad-root F:\baseline\MVAD `
  --output-dir F:\baseline\MVREC\ablation\mint5_core_rngfix_0610_logs `
  --mode train `
  --keep-going `
  --only full_mvrec stable_mvrec `
  trainer.epoch_full=5 `
  trainer.test_start_epoch=5 `
  trainer.test_per_epoch=5 `
  trainer.data.batch_size_per_gpu_test=1 `
  trainer.data.num_workers_per_gpu=0 `
  fvcore_is=False `
  "data.cls_names=['mint']" `
  data.json_root=F:/baseline/MVREC/ablation/mint_subset_jsons `
  --logdir-prefix mvrec_mint5_core_rngfix_0610
