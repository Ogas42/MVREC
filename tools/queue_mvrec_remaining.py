import argparse
import json
import subprocess
import time
from pathlib import Path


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
	try:
		data = json.loads(proc.stdout)
	except json.JSONDecodeError:
		return []
	if isinstance(data, dict):
		return [data]
	return data


def active_mvad_train(processes):
	active = []
	for proc in processes:
		cmd = proc.get("CommandLine") or ""
		if "run.py" in cmd and "-m train" in cmd and "configs" in cmd:
			active.append(proc)
	return active


def active_ablation_runner(processes):
	active = []
	for proc in processes:
		cmd = proc.get("CommandLine") or ""
		if "run_mvrec_ablation_full.py" in cmd:
			active.append(proc)
	return active


def wait_for_existing_train(args):
	wait_log = Path(args.output_dir) / "queue_wait_status.log"
	while True:
		processes = list_python_commands()
		active = active_mvad_train(processes) + active_ablation_runner(processes)
		if not active:
			wait_log.parent.mkdir(parents=True, exist_ok=True)
			with open(wait_log, "a", encoding="utf-8") as f:
				f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} no active MVAD train/ablation runner process; starting queued runner\n")
			return
		pids = ", ".join(str(proc.get("ProcessId")) for proc in active)
		msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} waiting for active MVAD train/ablation runner process(es): {pids}"
		print(msg, flush=True)
		wait_log.parent.mkdir(parents=True, exist_ok=True)
		with open(wait_log, "a", encoding="utf-8") as f:
			f.write(msg + "\n")
		time.sleep(args.poll_sec)


def main(args):
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	wait_for_existing_train(args)
	cmd = [
		"python",
		"tools\\run_mvrec_ablation_full.py",
		"--mvad-root",
		args.mvad_root,
		"--output-dir",
		args.output_dir,
		"--mode",
		args.mode,
		"--keep-going",
		"--skip-complete",
	]
	if args.logdir_prefix:
		cmd.extend(["--logdir-prefix", args.logdir_prefix])
	if args.only:
		cmd.append("--only")
		cmd.extend(args.only)
	cmd.extend(args.opts)
	log_path = out_dir / "queue_mvrec_remaining.log"
	print(" ".join(cmd), flush=True)
	with open(log_path, "w", encoding="utf-8", errors="ignore") as f:
		proc = subprocess.run(cmd, cwd=args.mvrec_root, stdout=f, stderr=subprocess.STDOUT, text=True)
	if proc.returncode != 0:
		raise SystemExit(proc.returncode)
	print(f"saved: {log_path}")
	if args.summarize:
		summary_cmds = [
			[
				"python",
				"tools\\summarize_mvrec_ablations.py",
				"--runs-root",
				args.output_dir,
				"--output",
				args.summary_output,
			],
			[
				"python",
				"tools\\verify_full_ablation_summary.py",
				"--input",
				args.summary_output,
				"--output",
				args.verify_output,
			],
			[
				"python",
				"tools\\render_ablation_report.py",
				"--summary",
				args.summary_output,
				"--output",
				args.report_output,
			],
			[
				"python",
				"tools\\audit_mvrec_completion.py",
				"--mvrec-root",
				args.mvrec_root,
				"--mvad-root",
				args.mvad_root,
				"--output",
				args.audit_output,
				"--markdown-output",
				args.audit_markdown_output,
			],
		]
		with open(log_path, "a", encoding="utf-8", errors="ignore") as f:
			for summary_cmd in summary_cmds:
				f.write("\n" + " ".join(summary_cmd) + "\n")
				f.flush()
				proc = subprocess.run(summary_cmd, cwd=args.mvrec_root, stdout=f, stderr=subprocess.STDOUT, text=True)
				if proc.returncode != 0:
					raise SystemExit(proc.returncode)


def parse_args():
	parser = argparse.ArgumentParser(description="Wait for active MVAD training, then run remaining MV-REC ablations.")
	parser.add_argument("--mvrec-root", default=r"F:\baseline\MVREC")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation\full_run_logs")
	parser.add_argument("--mode", choices=["train", "test"], default="train")
	parser.add_argument("--poll-sec", type=int, default=300)
	parser.add_argument("--logdir-prefix", default="mvrec_ablation")
	parser.set_defaults(summarize=True)
	parser.add_argument("--summarize", dest="summarize", action="store_true")
	parser.add_argument("--no-summarize", dest="summarize", action="store_false")
	parser.add_argument("--summary-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_summary.csv")
	parser.add_argument("--verify-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_summary_verify.json")
	parser.add_argument("--report-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_report.md")
	parser.add_argument("--audit-output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.json")
	parser.add_argument("--audit-markdown-output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.md")
	parser.add_argument("--only", nargs="*", default=[])
	parser.add_argument("opts", nargs="*", help="Additional MVAD config overrides for the runner.")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
