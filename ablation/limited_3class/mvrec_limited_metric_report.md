# MV-REC Limited Metric Proof

This bounded run uses MVAD model, Real-IAD split data, anomaly-map computation, and Evaluator.run on a balanced OK/NG subset. It proves the metric pipeline, not final paper-quality performance.

| name | category | class | num_images | loss_mean | mAUROC_sp_max | mAP_sp_max |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | baseline | audiojack | 10.0000 | 232.7187 | 1.0000 | 1.0000 |
| baseline | baseline | pcb | 10.0000 | 232.7187 | 0.3600 | 0.5079 |
| baseline | baseline | zipper | 10.0000 | 232.7187 | 0.5200 | 0.5311 |
| plugin_skeleton | control | audiojack | 10.0000 | 241.3042 | 0.4444 | 0.1667 |
| plugin_skeleton | control | pcb | 10.0000 | 241.3042 | 0.3200 | 0.5546 |
| plugin_skeleton | control | zipper | 10.0000 | 241.3042 | 0.6000 | 0.6944 |
| query_veil | target_query_calibration | audiojack | 10.0000 | 104.5437 | 0.4444 | 0.1667 |
| query_veil | target_query_calibration | pcb | 10.0000 | 104.5437 | 0.4000 | 0.5089 |
| query_veil | target_query_calibration | zipper | 10.0000 | 104.5437 | 0.4000 | 0.4968 |
| load_only | support_load_calibration | audiojack | 10.0000 | 139.9622 | 0.8889 | 0.5000 |
| load_only | support_load_calibration | pcb | 10.0000 | 139.9622 | 0.6000 | 0.6787 |
| load_only | support_load_calibration | zipper | 10.0000 | 139.9622 | 1.0000 | 1.0000 |
| refdev_only | support_reference_calibration | audiojack | 10.0000 | 174.2673 | 1.0000 | 1.0000 |
| refdev_only | support_reference_calibration | pcb | 10.0000 | 174.2673 | 0.4000 | 0.5857 |
| refdev_only | support_reference_calibration | zipper | 10.0000 | 174.2673 | 0.6000 | 0.6167 |
| lrc | joint_load_reference_calibration | audiojack | 10.0000 | 50.6102 | 0.7778 | 0.3333 |
| lrc | joint_load_reference_calibration | pcb | 10.0000 | 50.6102 | 0.4400 | 0.5422 |
| lrc | joint_load_reference_calibration | zipper | 10.0000 | 50.6102 | 0.5200 | 0.6476 |
| gate | context_injection_calibration | audiojack | 10.0000 | 125.3333 | 0.3333 | 0.1429 |
| gate | context_injection_calibration | pcb | 10.0000 | 125.3333 | 0.3200 | 0.4467 |
| gate | context_injection_calibration | zipper | 10.0000 | 125.3333 | 0.8000 | 0.7862 |
| full_mvrec | full | audiojack | 10.0000 | 148.0555 | 0.4444 | 0.1667 |
| full_mvrec | full | pcb | 10.0000 | 148.0555 | 0.3200 | 0.5639 |
| full_mvrec | full | zipper | 10.0000 | 148.0555 | 0.4800 | 0.5254 |
