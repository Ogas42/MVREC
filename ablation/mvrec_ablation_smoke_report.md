# MV-REC Ablation Smoke Evidence

This report proves that each categorized ablation config executes a forward/backward batch and exposes the expected diagnostics. It is not a replacement for full 100-epoch metric runs.

| name | category | loss_mean | diag_query_mask_mean | diag_overuse_mean | diag_gate_mean | diag_support_dev_mean | classes_seen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | baseline | 12.4318 |  |  |  |  | audiojack |
| plugin_skeleton | control | 12.5738 | 0.0000 | 0.0000 | 1.0000 | 0.2154 | plastic_plug |
| query_veil | target_query_calibration | 11.3459 | 0.6170 | 0.0000 | 1.0000 | 0.1705 | fire_hood |
| load_only | support_load_calibration | 10.9439 | 0.0000 | 0.4548 | 1.0000 | 0.1855 | vcpill |
| refdev_only | support_reference_calibration | 12.7907 | 0.0000 | 0.0000 | 1.0000 | 0.2138 | plastic_nut |
| lrc | joint_load_reference_calibration | 12.6000 | 0.0000 | 0.5313 | 1.0000 | 0.1999 | switch |
| gate | context_injection_calibration | 13.6504 | 0.0000 | 0.0000 | 0.8808 | 0.2014 | pcb |
| full_mvrec | full | 11.9502 | 0.6678 | 0.3258 | 0.8808 | 0.2361 | usb_adaptor |
