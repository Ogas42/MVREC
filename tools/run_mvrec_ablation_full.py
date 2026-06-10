import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path


RUNS = [
	("baseline", "baseline", "configs/mvad/mvad_realiad_split.py"),
	("plugin_skeleton", "control", "configs/mvad/mvad_realiad_mvrec_skeleton.py"),
	("query_veil", "target_query_calibration", "configs/mvad/mvad_realiad_mvrec_query_veil.py"),
	("load_only", "support_load_calibration", "configs/mvad/mvad_realiad_mvrec_load_only.py"),
	("refdev_only", "support_reference_calibration", "configs/mvad/mvad_realiad_mvrec_refdev_only.py"),
	("lrc", "joint_load_reference_calibration", "configs/mvad/mvad_realiad_mvrec_lrc.py"),
	("gate", "context_injection_calibration", "configs/mvad/mvad_realiad_mvrec_gate.py"),
	("full_mvrec", "full", "configs/mvad/mvad_realiad_mvrec.py"),
	("stable_mvrec", "stable_full", "configs/mvad/mvad_realiad_mvrec_stable.py"),
]


def run_dir_name(config, name):
	cfg_path = Path(config).with_suffix("")
	cfg_token = str(cfg_path).replace("\\", "_").replace("/", "_")
	return f"MVADTrainer_{cfg_token}_mvrec_ablation_{name}"


def has_metric_table(log_path):
	if not log_path.exists():
		return False
	text = log_path.read_text(encoding="utf-8", errors="ignore")
	return "| Name" in text and "mAUROC" in text


def is_complete(mvad_root, config, name, log_path):
	run_dir = Path(mvad_root) / "runs" / run_dir_name(config, name)
	return (run_dir / "metric.txt").exists() or has_metric_table(log_path)


def now_str():
	return time.strftime("%Y-%m-%d %H:%M:%S")


def save_status(out_dir, rows):
	status_path = out_dir / "mvrec_ablation_full_status.json"
	status_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
	csv_path = out_dir / "mvrec_ablation_full_status.csv"
	if rows:
		fieldnames = [
			"name",
			"category",
			"config",
			"mode",
			"state",
			"returncode",
			"elapsed_sec",
			"started_at",
			"finished_at",
			"log",
			"command",
		]
		with open(csv_path, "w", encoding="utf-8", newline="") as f:
			writer = csv.DictWriter(f, fieldnames=fieldnames)
			writer.writeheader()
			writer.writerows(rows)
	return status_path, csv_path


def run_cmd(cmd, cwd, log_path):
	log_path.parent.mkdir(parents=True, exist_ok=True)
	f = open(log_path, "w", encoding="utf-8", errors="ignore")
	start = time.time()
	env = os.environ.copy()
	mvrec_root = str(Path(__file__).resolve().parents[1])
	pythonpath = env.get("PYTHONPATH", "")
	env["PYTHONPATH"] = mvrec_root if not pythonpath else f"{mvrec_root}{os.pathsep}{pythonpath}"
	proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, text=True, env=env)
	return proc, f, start


def log_tail(log_path: Path, max_lines: int) -> str:
	if max_lines <= 0 or not log_path.exists():
		return ""
	lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
	lines = [line.strip() for line in lines if line.strip()]
	return " | ".join(lines[-max_lines:])


def wait_with_heartbeat(proc, log_path: Path, start: float, heartbeat_sec: float, heartbeat_lines: int) -> int:
	if heartbeat_sec <= 0:
		return proc.wait()
	while True:
		try:
			return proc.wait(timeout=heartbeat_sec)
		except subprocess.TimeoutExpired:
			elapsed = time.time() - start
			tail = log_tail(log_path, heartbeat_lines)
			if tail:
				print(f"[heartbeat] elapsed={elapsed:.1f}s log={log_path} tail: {tail}", flush=True)
			else:
				print(f"[heartbeat] elapsed={elapsed:.1f}s log={log_path}", flush=True)


def main(args):
	out_dir = Path(args.output_dir).resolve()
	out_dir.mkdir(parents=True, exist_ok=True)
	if args.only:
		run_map = {name: (name, category, config) for name, category, config in RUNS}
		for item in list(args.only):
			if "=" in item:
				args.opts.append(item)
				args.only.remove(item)
		unknown = [name for name in args.only if name not in run_map]
		if unknown:
			raise SystemExit(f"Unknown run name(s): {', '.join(unknown)}")
		run_items = [run_map[name] for name in args.only]
	else:
		run_items = RUNS
	rows = []
	for name, category, config in run_items:
		opts = list(args.opts)
		if args.logdir_prefix:
			opts.append(f"trainer.logdir_sub='{args.logdir_prefix}_{name}'")
		cmd = ["python", "run.py", "-c", config, "-m", args.mode] + opts
		log_path = out_dir / f"{name}_{args.mode}.log"
		if args.skip_complete and is_complete(args.mvad_root, config, name, log_path):
			row = {
				"name": name,
				"category": category,
				"config": config,
				"mode": args.mode,
				"state": "skipped_complete",
				"returncode": "",
				"elapsed_sec": "",
				"started_at": "",
				"finished_at": "",
				"log": str(log_path),
				"command": " ".join(cmd),
			}
			rows.append(row)
			save_status(out_dir, rows)
			print(f"skip complete: {name}", flush=True)
			continue
		print(" ".join(cmd), flush=True)
		row = {
			"name": name,
			"category": category,
			"config": config,
			"mode": args.mode,
			"state": "running",
			"returncode": "",
			"elapsed_sec": "",
			"started_at": now_str(),
			"finished_at": "",
			"log": str(log_path),
			"command": " ".join(cmd),
		}
		rows.append(row)
		save_status(out_dir, rows)
		proc, log_file, start = run_cmd(cmd, args.mvad_root, log_path)
		try:
			code = wait_with_heartbeat(proc, log_path, start, args.heartbeat_sec, args.heartbeat_lines)
		finally:
			log_file.close()
		elapsed = time.time() - start
		row["state"] = "done" if code == 0 else "failed"
		row["returncode"] = code
		row["elapsed_sec"] = elapsed
		row["finished_at"] = now_str()
		save_status(out_dir, rows)
		if code != 0 and not args.keep_going:
			break

	status_path, csv_path = save_status(out_dir, rows)
	print(f"saved: {status_path}")
	print(f"saved: {csv_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Sequential full MV-REC ablation train/test runner.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation\full_run_logs")
	parser.add_argument("--mode", choices=["train", "test"], default="train")
	parser.add_argument("--only", nargs="*", default=[])
	parser.add_argument("--keep-going", action="store_true")
	parser.add_argument("--skip-complete", action="store_true")
	parser.add_argument("--logdir-prefix", default="mvrec_ablation")
	parser.add_argument("--heartbeat-sec", type=float, default=30.0, help="Print periodic log tail while each child run is active. Use 0 to disable.")
	parser.add_argument("--heartbeat-lines", type=int, default=3, help="Number of recent non-empty log lines to print in each heartbeat.")
	parser.add_argument("opts", nargs="*", help="Additional MVAD config overrides.")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
