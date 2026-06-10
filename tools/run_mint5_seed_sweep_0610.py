import subprocess
import sys
from pathlib import Path


def run_seed(root: Path, seed: int) -> int:
	cmd = [
		sys.executable,
		"tools/run_mvrec_ablation_full.py",
		"--mvad-root",
		r"F:\baseline\MVAD",
		"--output-dir",
		rf"F:\baseline\MVREC\ablation\mint5_seed{seed}_rngfix_0610_logs",
		"--mode",
		"train",
		"--keep-going",
		"--only",
		"baseline",
		"full_mvrec",
		"seed=" + str(seed),
		"trainer.epoch_full=5",
		"trainer.test_start_epoch=5",
		"trainer.test_per_epoch=5",
		"trainer.data.batch_size_per_gpu_test=1",
		"trainer.data.num_workers_per_gpu=0",
		"fvcore_is=False",
		"data.cls_names=['mint']",
		"data.json_root=F:/baseline/MVREC/ablation/mint_subset_jsons",
		"--logdir-prefix",
		f"mvrec_mint5_seed{seed}_rngfix_0610",
	]
	print(" ".join(cmd), flush=True)
	return subprocess.call(cmd, cwd=root)


def main():
	root = Path(__file__).resolve().parents[1]
	code = 0
	for seed in (43, 44):
		code = run_seed(root, seed)
		if code != 0:
			break
	raise SystemExit(code)


if __name__ == "__main__":
	main()
