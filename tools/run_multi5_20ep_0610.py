import subprocess
import sys
from pathlib import Path


def main():
	root = Path(__file__).resolve().parents[1]
	classes = "['audiojack','bottle_cap','mint','pcb','usb']"
	cmd = [
		sys.executable,
		"tools/run_mvrec_ablation_full.py",
		"--mvad-root",
		r"F:\baseline\MVAD",
		"--output-dir",
		r"F:\baseline\MVREC\ablation\multi5_20ep_0610_logs",
		"--mode",
		"train",
		"--keep-going",
		"--only",
		"baseline",
		"plugin_skeleton",
		"full_mvrec",
		"trainer.epoch_full=20",
		"trainer.test_start_epoch=20",
		"trainer.test_per_epoch=20",
		"trainer.data.batch_size_per_gpu_test=1",
		"trainer.data.num_workers_per_gpu=0",
		"fvcore_is=False",
		f"data.cls_names={classes}",
		"data.json_root=F:/baseline/MVREC/ablation/multi5_subset_jsons",
		"--logdir-prefix",
		"mvrec_multi5_20ep_0610",
	]
	print(" ".join(cmd), flush=True)
	raise SystemExit(subprocess.call(cmd, cwd=root))


if __name__ == "__main__":
	main()
