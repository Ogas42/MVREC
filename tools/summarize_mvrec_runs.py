import argparse
import csv
import json
import re
from pathlib import Path


METRICS = [
	"mAUROC_sa_max",
	"mAP_sa_max",
	"mF1_max_sa_max",
	"mAUROC_sp_max",
	"mAP_sp_max",
	"mF1_max_sp_max",
	"mAUROC_px",
	"mAP_px",
	"mF1_max_px",
	"mAUPRO_px",
]


STATUS_JSON = "mvrec_ablation_full_status.json"
STATUS_CSV = "mvrec_ablation_full_status.csv"


def read_status_rows(log_dir: Path):
	json_path = log_dir / STATUS_JSON
	csv_path = log_dir / STATUS_CSV
	if json_path.exists():
		with json_path.open("r", encoding="utf-8") as f:
			rows = json.load(f)
		if not isinstance(rows, list):
			raise ValueError(f"{json_path} must contain a list of run status rows.")
		return rows, json_path
	if csv_path.exists():
		with csv_path.open("r", encoding="utf-8", newline="") as f:
			return list(csv.DictReader(f)), csv_path
	raise FileNotFoundError(f"Neither {json_path} nor {csv_path} exists.")


def config_token(config: str) -> str:
	cfg_path = Path(config).with_suffix("")
	return str(cfg_path).replace("\\", "_").replace("/", "_")


def parse_logdir_sub(command: str):
	if not command:
		return None
	match = re.search(r"trainer\.logdir_sub=(?:'([^']+)'|\"([^\"]+)\"|([^\s]+))", command)
	if not match:
		return None
	return next(group for group in match.groups() if group)


def default_run_dir_name(config: str, name: str) -> str:
	return f"MVADTrainer_{config_token(config)}_mvrec_ablation_{name}"


def run_dir_from_logdir_sub(config: str, logdir_sub: str) -> str:
	return f"MVADTrainer_{config_token(config)}_{logdir_sub}"


def unique_metric_dir(mvad_root: Path, config: str, name: str):
	runs_root = mvad_root / "runs"
	if not runs_root.exists():
		return None
	token = config_token(config)
	matches = [
		path
		for path in runs_root.glob(f"MVADTrainer_{token}_*{name}*")
		if path.is_dir() and (path / "metric.txt").exists()
	]
	if len(matches) == 1:
		return matches[0]
	return None


def infer_run_dir(mvad_root: Path, row):
	if row.get("run_dir"):
		return Path(row["run_dir"])

	name = str(row.get("name", ""))
	config = str(row.get("config", ""))
	command = str(row.get("command", ""))
	candidates = []

	logdir_sub = parse_logdir_sub(command)
	if config and logdir_sub:
		candidates.append(mvad_root / "runs" / run_dir_from_logdir_sub(config, logdir_sub))
	if config and name:
		candidates.append(mvad_root / "runs" / default_run_dir_name(config, name))

	for path in candidates:
		if (path / "metric.txt").exists():
			return path
	for path in candidates:
		if path.exists():
			return path

	if config and name:
		unique = unique_metric_dir(mvad_root, config, name)
		if unique is not None:
			return unique
	return candidates[0] if candidates else None


def parse_metric_file(metric_path: Path):
	if not metric_path.exists():
		return None
	rows = []
	for line in metric_path.read_text(encoding="utf-8", errors="ignore").splitlines():
		values = [cell for cell in re.split(r"[\t,\s]+", line.strip()) if cell]
		if not values:
			continue
		try:
			[float(value) for value in values]
		except ValueError:
			continue
		rows.append(values)
	if not rows:
		return None
	values = rows[-1][: len(METRICS)]
	values.extend([""] * (len(METRICS) - len(values)))
	return {"metric_row": str(len(rows)), **dict(zip(METRICS, values))}


def format_elapsed(value):
	try:
		return f"{float(value):.1f}"
	except (TypeError, ValueError):
		return "" if value is None else str(value)


def build_summary_rows(mvad_root: Path, status_rows):
	out = []
	for row in status_rows:
		run_dir = infer_run_dir(mvad_root, row)
		metric_path = run_dir / "metric.txt" if run_dir is not None else None
		metric = parse_metric_file(metric_path) if metric_path is not None else None

		rec = {
			"name": str(row.get("name", "")),
			"category": str(row.get("category", "")),
			"state": str(row.get("state", "")),
			"returncode": str(row.get("returncode", "")),
			"elapsed_sec": format_elapsed(row.get("elapsed_sec", "")),
			"metric_status": "ok" if metric else "missing",
			"metric_row": metric["metric_row"] if metric else "",
			"run_dir": str(run_dir) if run_dir is not None else "",
			"metric_path": str(metric_path) if metric_path is not None else "",
		}
		for metric_name in METRICS:
			rec[metric_name] = metric.get(metric_name, "") if metric else ""
		out.append(rec)
	return out


def resolve_outputs(output: Path):
	if output.suffix.lower() == ".md":
		return output, output.with_suffix(".csv")
	if output.suffix.lower() == ".csv":
		return output.with_suffix(".md"), output
	if output.exists() and output.is_dir():
		return output / "mvrec_run_summary.md", output / "mvrec_run_summary.csv"
	return output / "mvrec_run_summary.md", output / "mvrec_run_summary.csv"


def markdown_escape(value):
	return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def write_markdown(path: Path, rows, source_path: Path):
	fieldnames = summary_fieldnames()
	lines = [
		"# MV-REC Run Summary",
		"",
		f"- status: `{source_path}`",
		f"- runs: `{source_path.parent}`",
		f"- rows: {len(rows)}",
		"",
		"| " + " | ".join(fieldnames) + " |",
		"| " + " | ".join(["---"] * len(fieldnames)) + " |",
	]
	for row in rows:
		lines.append("| " + " | ".join(markdown_escape(row.get(name, "")) for name in fieldnames) + " |")
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows):
	fieldnames = summary_fieldnames()
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def summary_fieldnames():
	return [
		"name",
		"category",
		"state",
		"returncode",
		"elapsed_sec",
		"metric_status",
		"metric_row",
		*METRICS,
		"run_dir",
		"metric_path",
	]


def main(args):
	mvad_root = Path(args.mvad_root).resolve()
	log_dir = Path(args.log_dir).resolve()
	output = Path(args.output).resolve()

	status_rows, source_path = read_status_rows(log_dir)
	rows = build_summary_rows(mvad_root, status_rows)
	md_path, csv_path = resolve_outputs(output)
	write_markdown(md_path, rows, source_path)
	write_csv(csv_path, rows)
	print(f"status: {source_path}")
	print(f"markdown: {md_path}")
	print(f"csv: {csv_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Summarize MV-REC ablation status and MVAD metric.txt files.")
	parser.add_argument("--mvad-root", required=True, help="Path to the MVAD repository root.")
	parser.add_argument("--log-dir", required=True, help="Directory containing mvrec_ablation_full_status.json/csv.")
	parser.add_argument("--output", required=True, help="Output .md/.csv path, prefix path, or directory.")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
