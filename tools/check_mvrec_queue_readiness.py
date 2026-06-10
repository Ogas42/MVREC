import argparse
import json
import subprocess
from pathlib import Path


BASELINE_FULL_RUNNER = "run_mvrec_ablation_full.py"
QUEUE_RUNNER = "queue_mvrec_remaining.py"
REMAINING_RUNS = {
	"plugin_skeleton",
	"query_veil",
	"load_only",
	"refdev_only",
	"lrc",
	"gate",
}


def list_python_commands():
	try:
		import psutil

		out = []
		for proc in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
			info = proc.info
			if "python" not in (info.get("name") or "").lower():
				continue
			out.append(
				{
					"pid": info.get("pid"),
					"ppid": info.get("ppid"),
					"cmd": " ".join(info.get("cmdline") or []),
				}
			)
		return out
	except Exception:
		pass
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
	if not proc.stdout.strip():
		return []
	data = json.loads(proc.stdout)
	if isinstance(data, dict):
		data = [data]
	return [
		{
			"pid": row.get("ProcessId"),
			"ppid": row.get("ParentProcessId"),
			"cmd": row.get("CommandLine") or "",
		}
		for row in data
	]


def read_json(path: Path):
	if not path.exists():
		return None
	return json.loads(path.read_text(encoding="utf-8"))


def main(args):
	processes = list_python_commands()
	full_runners = [p for p in processes if BASELINE_FULL_RUNNER in p["cmd"]]
	queue_runners = [p for p in processes if QUEUE_RUNNER in p["cmd"]]
	active_train = [p for p in processes if "run.py" in p["cmd"] and "-m train" in p["cmd"] and "configs" in p["cmd"]]
	live_status = read_json(Path(args.live_status))
	by_name = {row.get("name"): row for row in live_status or []}
	incomplete_remaining = sorted(
		name for name in REMAINING_RUNS if not by_name.get(name, {}).get("has_metric")
	)
	queue_cmd = queue_runners[0]["cmd"] if queue_runners else ""
	queue_has_skip_complete_path = bool(queue_runners)
	full_runner_cmd = full_runners[0]["cmd"] if full_runners else ""
	full_runner_is_baseline_full_only = "--only baseline full_mvrec" in full_runner_cmd
	ready = {
		"status": "pass"
		if full_runners and queue_runners and full_runner_is_baseline_full_only and incomplete_remaining
		else "incomplete",
		"full_runner_pids": [p["pid"] for p in full_runners],
		"queue_runner_pids": [p["pid"] for p in queue_runners],
		"active_train_pids": [p["pid"] for p in active_train],
		"full_runner_command": full_runner_cmd,
		"queue_command": queue_cmd,
		"full_runner_is_baseline_full_only": full_runner_is_baseline_full_only,
		"queue_running": bool(queue_runners),
		"queue_waits_before_remaining_runner": queue_has_skip_complete_path,
		"remaining_runs_without_metrics": incomplete_remaining,
		"expected_remaining_runs": sorted(REMAINING_RUNS),
		"live_status": args.live_status,
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(ready, indent=2), encoding="utf-8")
	print(json.dumps(ready, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Check whether the queued MV-REC ablation continuation is ready.")
	parser.add_argument("--live-status", default=r"F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\full_run_logs\mvrec_queue_readiness.json")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
