import argparse
import csv
import json
import re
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
]


PROGRESS_RE = re.compile(r"Train:\s+([0-9.]+)%\s+\[(\d+)/(\d+)\]\s+\s*\[([0-9.]+)/([0-9.]+)\]")


def read_text(path: Path) -> str:
	if not path.exists():
		return ""
	return path.read_text(encoding="utf-8", errors="ignore")


def latest_progress(text: str):
	matches = list(PROGRESS_RE.finditer(text))
	if not matches:
		return {}
	match = matches[-1]
	return {
		"progress_percent": float(match.group(1)),
		"iter": int(match.group(2)),
		"iter_full": int(match.group(3)),
		"epoch": float(match.group(4)),
		"epoch_full": float(match.group(5)),
	}


def has_metric_table(text: str) -> bool:
	return "| Name" in text and "mAUROC" in text


def list_python_commands():
	try:
		import psutil

		processes = []
		for proc in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
			info = proc.info
			name = info.get("name") or ""
			if "python" not in name.lower():
				continue
			cmdline = info.get("cmdline") or []
			processes.append(
				{
					"ProcessId": info.get("pid"),
					"ParentProcessId": info.get("ppid"),
					"CommandLine": " ".join(cmdline),
				}
			)
		return processes
	except Exception:
		pass
	try:
		proc = subprocess.run(
			[
				"powershell.exe",
				"-NoProfile",
				"-Command",
				"Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress",
			],
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE,
			text=True,
			check=False,
		)
	except Exception:
		return []
	if not proc.stdout.strip():
		return []
	try:
		data = json.loads(proc.stdout)
	except json.JSONDecodeError:
		return []
	if isinstance(data, dict):
		data = [data]
	return data


def active_processes_for(name: str, config: str, processes):
	active = []
	config_base = Path(config).name
	for proc in processes:
		cmd = proc.get("CommandLine") or ""
		if config in cmd or config_base in cmd or f"mvrec_ablation_{name}" in cmd:
			active.append(str(proc.get("ProcessId", "")))
	return active


def active_runner_processes(processes):
	active = []
	for proc in processes:
		cmd = proc.get("CommandLine") or ""
		if "run_mvrec_ablation_full.py" in cmd:
			active.append(str(proc.get("ProcessId", "")))
	return active


def run_dir_name(config: str, name: str) -> str:
	cfg_path = Path(config).with_suffix("")
	cfg_token = str(cfg_path).replace("\\", "_").replace("/", "_")
	return f"MVADTrainer_{cfg_token}_mvrec_ablation_{name}"


def log_age_seconds(log_path: Path):
	if not log_path.exists():
		return None
	return max(time.time() - log_path.stat().st_mtime, 0.0)


def infer_state(active_pids, log_text, run_dir: Path, log_age):
	if active_pids:
		return "running"
	if log_age is not None and log_age < 180 and latest_progress(log_text):
		return "running"
	if (run_dir / "metric.txt").exists() or has_metric_table(log_text):
		return "complete"
	if (run_dir / "ckpt.pth").exists():
		return "partial"
	if "ModuleNotFoundError: No module named 'accimage'" in log_text:
		return "failed_stale_accimage"
	if "Traceback" in log_text or "ModuleNotFoundError" in log_text:
		return "failed"
	if log_text:
		return "unknown"
	return "missing"


def main(args):
	mvad_root = Path(args.mvad_root)
	out_dir = Path(args.output_dir)
	processes = list_python_commands()
	runner_pids = active_runner_processes(processes)
	rows = []
	for name, category, config in RUNS:
		log_path = out_dir / f"{name}_{args.mode}.log"
		log_text = read_text(log_path)
		run_dir = mvad_root / "runs" / run_dir_name(config, name)
		active_pids = active_processes_for(name, config, processes)
		age = log_age_seconds(log_path)
		progress = latest_progress(log_text)
		row = {
			"name": name,
			"category": category,
			"config": config,
			"active_pids": ",".join(active_pids),
			"runner_pids": ",".join(runner_pids),
			"log": str(log_path),
			"log_age_sec": "" if age is None else round(age, 1),
			"run_dir": str(run_dir),
			"has_ckpt": (run_dir / "ckpt.pth").exists(),
			"has_net": (run_dir / "net.pth").exists(),
			"has_metric": (run_dir / "metric.txt").exists(),
		}
		row["state"] = infer_state(active_pids, log_text, run_dir, age)
		row.update(progress)
		rows.append(row)

	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
	csv_path = out.with_suffix(".csv")
	fieldnames = sorted({key for row in rows for key in row})
	with open(csv_path, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)
	print(json.dumps(rows, indent=2))
	print(f"saved: {out}")
	print(f"saved: {csv_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Check live/full MV-REC ablation training status.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation\full_run_logs")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json")
	parser.add_argument("--mode", choices=["train", "test"], default="train")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
