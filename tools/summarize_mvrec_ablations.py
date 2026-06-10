import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List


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


RUN_NAMES = {
	"baseline",
	"plugin_skeleton",
	"query_veil",
	"load_only",
	"refdev_only",
	"lrc",
	"gate",
	"full_mvrec",
}


def parse_markdown_tables(text: str) -> List[Dict[str, str]]:
	rows = []
	header = None
	lines = text.splitlines()
	for line in lines:
		if not line.strip().startswith("|"):
			continue
		if re.match(r"^\|\s*:?-+", line):
			continue
		cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
		if not cells:
			continue
		if cells[0] == "Name":
			header = cells
			continue
		if header is None:
			continue
		if len(cells) != len(header):
			continue
		row = dict(zip(header, cells))
		if "Name" in row:
			rows.append(row)
	return rows


def best_metric_value(value: str) -> str:
	# Handles both direct metric cells and "95.300 (100 epoch)" max cells.
	match = re.search(r"-?\d+(?:\.\d+)?", value or "")
	return match.group(0) if match else ""


def summarize_log(log_path: Path, run_name: str) -> List[Dict[str, str]]:
	text = log_path.read_text(encoding="utf-8", errors="ignore")
	rows = parse_markdown_tables(text)
	out = []
	for row in rows:
		if row.get("Name") == "":
			continue
		rec = {"run": run_name, "class": row.get("Name", "")}
		for metric in METRICS:
			rec[metric] = best_metric_value(row.get(metric, ""))
			rec[f"{metric}_max"] = best_metric_value(row.get(f"{metric} (Max)", ""))
		out.append(rec)
	return out


def infer_run_name(log_path: Path) -> str:
	stem = log_path.stem
	for suffix in ("_train", "_test"):
		if stem.endswith(suffix):
			candidate = stem[: -len(suffix)]
			if candidate in RUN_NAMES:
				return candidate
	parts = log_path.parent.name.split("_mvrec_ablation_")
	if len(parts) == 2 and parts[1] in RUN_NAMES:
		return parts[1]
	return log_path.parent.name


def discover_logs(root: Path) -> Iterable[Path]:
	for pattern in ("**/log_train.txt", "**/log_test.txt", "**/*.log"):
		yield from root.glob(pattern)


def main(args):
	root = Path(args.runs_root)
	logs = list(discover_logs(root))
	if not logs:
		raise FileNotFoundError(f"No logs found under {root}")
	all_rows = []
	for log_path in logs:
		run_name = infer_run_name(log_path)
		rows = summarize_log(log_path, run_name)
		if rows:
			all_rows.extend(rows)
			print(f"{run_name}: {len(rows)} rows from {log_path}")
	if not all_rows:
		if not args.allow_empty:
			raise RuntimeError("No MVAD metric tables parsed from logs.")
		print("No MVAD metric tables parsed from logs; writing an empty summary because --allow-empty was set.")

	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fieldnames = ["run", "class"]
	for metric in METRICS:
		fieldnames.extend([metric, f"{metric}_max"])
	with open(out_path, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(all_rows)
	print(f"saved: {out_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Summarize class-wise MV-REC ablation metrics from MVAD logs.")
	parser.add_argument("--runs-root", default="runs")
	parser.add_argument("--output", default="ablation/mvrec_ablation_summary.csv")
	parser.add_argument("--allow-empty", action="store_true")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
