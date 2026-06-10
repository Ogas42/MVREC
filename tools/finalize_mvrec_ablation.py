import argparse
import subprocess
from pathlib import Path


def run_step(cmd, cwd, log_file, allow_fail=False):
	log_file.write("\n" + " ".join(cmd) + "\n")
	log_file.flush()
	proc = subprocess.run(cmd, cwd=cwd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
	if proc.returncode != 0 and not allow_fail:
		raise SystemExit(proc.returncode)
	return proc.returncode


def main(args):
	mvrec_root = Path(args.mvrec_root)
	log_path = Path(args.log)
	log_path.parent.mkdir(parents=True, exist_ok=True)
	steps = [
		[
			"python",
			"tools\\check_mvrec_full_status.py",
			"--mvad-root",
			args.mvad_root,
			"--output-dir",
			args.runs_root,
			"--output",
			args.live_status,
		],
		[
			"python",
			"tools\\check_mvrec_queue_readiness.py",
			"--live-status",
			args.live_status,
			"--output",
			args.queue_readiness,
		],
		[
			"python",
			"tools\\summarize_mvrec_ablations.py",
			"--runs-root",
			args.runs_root,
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
	with open(log_path, "w", encoding="utf-8", errors="ignore") as log_file:
		for cmd in steps:
			run_step(cmd, cwd=mvrec_root, log_file=log_file, allow_fail=False)
	print(f"saved: {log_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Finalize MV-REC full ablation evidence after all runs complete.")
	parser.add_argument("--mvrec-root", default=r"F:\baseline\MVREC")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--runs-root", default=r"F:\baseline\MVREC\ablation\full_run_logs")
	parser.add_argument("--live-status", default=r"F:\baseline\MVREC\ablation\full_run_logs\mvrec_full_live_status.json")
	parser.add_argument("--queue-readiness", default=r"F:\baseline\MVREC\ablation\full_run_logs\mvrec_queue_readiness.json")
	parser.add_argument("--summary-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_summary.csv")
	parser.add_argument("--verify-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_summary_verify.json")
	parser.add_argument("--report-output", default=r"F:\baseline\MVREC\ablation\mvrec_ablation_report.md")
	parser.add_argument("--audit-output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.json")
	parser.add_argument("--audit-markdown-output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.md")
	parser.add_argument("--log", default=r"F:\baseline\MVREC\ablation\full_run_logs\finalize_mvrec_ablation.log")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
