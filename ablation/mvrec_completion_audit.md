# MV-REC Completion Audit

Overall status: `incomplete`

## source
Status: `pass`

- `pass` core class exists: ReferenceBank
- `pass` core class exists: QueryVeil
- `pass` core class exists: LoadReferenceCalibration
- `pass` core class exists: MVRECSelector
- `pass` core class exists: EvidenceGate
- `pass` core class exists: MVREC_MVAS
- `pass` original MVAD class still exists: TopK
- `pass` original MVAD class still exists: KVG
- `pass` original MVAD class still exists: MVAS
- `pass` original MVAD class still exists: MID_LAYER
- `pass` original MVAD class still exists: MVAD
- `pass` use_mvrec=False returns original MVAD builder
- `pass` MVREC shim subclasses MID_LAYER and keeps original MVAD available
- `pass` diagnostic key present: target_dev
- `pass` diagnostic key present: adaptive_mask
- `pass` diagnostic key present: query_mask
- `pass` diagnostic key present: support_dev
- `pass` diagnostic key present: load
- `pass` diagnostic key present: overuse
- `pass` diagnostic key present: score_raw
- `pass` diagnostic key present: score_calibrated
- `pass` diagnostic key present: topk_index
- `pass` diagnostic key present: gate
- `pass` LRC subtracts load-reference penalty from raw score
- `pass` QueryVeil mask uses detached target deviation
- `pass` calibration penalty can detach
- `pass` EvidenceGate gates only cross-view context

## no_forbidden_integration
Status: `pass`

- `pass` MV-REC does not touch forbidden integration surface: trainer
- `pass` MV-REC does not touch forbidden integration surface: loss
- `pass` MV-REC does not touch forbidden integration surface: optim
- `pass` MV-REC does not touch forbidden integration surface: util/metric.py
- `pass` MV-REC does not touch forbidden integration surface: model/mvad.py
- `pass` MV-REC does not touch forbidden integration surface: run.py

## configs
Status: `pass`

- `pass` MVREC config exists: baseline
- `pass` MVREC config exists: plugin_skeleton
- `pass` MVREC plugin_skeleton switch use_query_veil=False
- `pass` MVREC plugin_skeleton switch use_lrc=False
- `pass` MVREC plugin_skeleton switch use_load=False
- `pass` MVREC plugin_skeleton switch use_reference_deviation=False
- `pass` MVREC plugin_skeleton switch use_gate=False
- `pass` MVREC plugin_skeleton switch use_random_mask=False
- `pass` MVREC config exists: query_veil
- `pass` MVREC query_veil switch use_query_veil=True
- `pass` MVREC query_veil switch use_lrc=False
- `pass` MVREC query_veil switch use_load=False
- `pass` MVREC query_veil switch use_reference_deviation=False
- `pass` MVREC query_veil switch use_gate=False
- `pass` MVREC config exists: load_only
- `pass` MVREC load_only switch use_query_veil=False
- `pass` MVREC load_only switch use_lrc=True
- `pass` MVREC load_only switch use_load=True
- `pass` MVREC load_only switch use_reference_deviation=False
- `pass` MVREC load_only switch use_gate=False
- `pass` MVREC config exists: refdev_only
- `pass` MVREC refdev_only switch use_query_veil=False
- `pass` MVREC refdev_only switch use_lrc=True
- `pass` MVREC refdev_only switch use_load=False
- `pass` MVREC refdev_only switch use_reference_deviation=True
- `pass` MVREC refdev_only switch use_gate=False
- `pass` MVREC config exists: lrc
- `pass` MVREC lrc switch use_query_veil=False
- `pass` MVREC lrc switch use_lrc=True
- `pass` MVREC lrc switch use_load=True
- `pass` MVREC lrc switch use_reference_deviation=True
- `pass` MVREC lrc switch use_gate=False
- `pass` MVREC config exists: gate
- `pass` MVREC gate switch use_query_veil=False
- `pass` MVREC gate switch use_lrc=False
- `pass` MVREC gate switch use_load=False
- `pass` MVREC gate switch use_reference_deviation=False
- `pass` MVREC gate switch use_gate=True
- `pass` MVREC config exists: full_mvrec
- `pass` MVREC full config enables use_mvrec
- `pass` MVREC full_mvrec switch use_query_veil=True
- `pass` MVREC full_mvrec switch use_lrc=True
- `pass` MVREC full_mvrec switch use_load=True
- `pass` MVREC full_mvrec switch use_reference_deviation=True
- `pass` MVREC full_mvrec switch use_gate=True
- `pass` MVREC full_mvrec switch use_random_mask=True
- `pass` MVAD config exists: baseline
- `pass` MVAD config exists: plugin_skeleton
- `pass` MVAD plugin_skeleton switch use_query_veil=False
- `pass` MVAD plugin_skeleton switch use_lrc=False
- `pass` MVAD plugin_skeleton switch use_load=False
- `pass` MVAD plugin_skeleton switch use_reference_deviation=False
- `pass` MVAD plugin_skeleton switch use_gate=False
- `pass` MVAD plugin_skeleton switch use_random_mask=False
- `pass` MVAD config exists: query_veil
- `pass` MVAD query_veil switch use_query_veil=True
- `pass` MVAD query_veil switch use_lrc=False
- `pass` MVAD query_veil switch use_load=False
- `pass` MVAD query_veil switch use_reference_deviation=False
- `pass` MVAD query_veil switch use_gate=False
- `pass` MVAD config exists: load_only
- `pass` MVAD load_only switch use_query_veil=False
- `pass` MVAD load_only switch use_lrc=True
- `pass` MVAD load_only switch use_load=True
- `pass` MVAD load_only switch use_reference_deviation=False
- `pass` MVAD load_only switch use_gate=False
- `pass` MVAD config exists: refdev_only
- `pass` MVAD refdev_only switch use_query_veil=False
- `pass` MVAD refdev_only switch use_lrc=True
- `pass` MVAD refdev_only switch use_load=False
- `pass` MVAD refdev_only switch use_reference_deviation=True
- `pass` MVAD refdev_only switch use_gate=False
- `pass` MVAD config exists: lrc
- `pass` MVAD lrc switch use_query_veil=False
- `pass` MVAD lrc switch use_lrc=True
- `pass` MVAD lrc switch use_load=True
- `pass` MVAD lrc switch use_reference_deviation=True
- `pass` MVAD lrc switch use_gate=False
- `pass` MVAD config exists: gate
- `pass` MVAD gate switch use_query_veil=False
- `pass` MVAD gate switch use_lrc=False
- `pass` MVAD gate switch use_load=False
- `pass` MVAD gate switch use_reference_deviation=False
- `pass` MVAD gate switch use_gate=True
- `pass` MVAD config exists: full_mvrec
- `pass` MVAD full config enables use_mvrec
- `pass` MVAD full_mvrec switch use_query_veil=True
- `pass` MVAD full_mvrec switch use_lrc=True
- `pass` MVAD full_mvrec switch use_load=True
- `pass` MVAD full_mvrec switch use_reference_deviation=True
- `pass` MVAD full_mvrec switch use_gate=True
- `pass` MVAD full_mvrec switch use_random_mask=True

## reference
Status: `pass`

- `pass` reference bank shapes match expected view-window descriptors
- `pass` reference bank shapes match expected view-window descriptors
- `pass` full reference precompute processed all normal samples

## evidence
Status: `incomplete`

- `pass` install sync verifier pass
- `pass` reference contract verifier pass
- `pass` runtime diagnostics verifier pass
- `pass` skeleton parity verifier pass
- `pass` smoke evidence verifier pass
- `pass` limited 3-class metrics verifier pass
- `incomplete` full 8-run ablation metrics verifier pass

## live_full_run
Status: `incomplete`

- `pass` full-run baseline is active or complete
- `incomplete` all 8 full ablation runs have final metrics

## queue_readiness
Status: `pass`

- `pass` queue readiness check pass
- `pass` remaining-run queue process is running
- `pass` active direct runner is limited to baseline/full_mvrec
