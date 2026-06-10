import argparse
import csv
from collections import defaultdict
from pathlib import Path


PRIMARY_METRICS = [
	"mAUROC_sa_max",
	"mAP_sa_max",
	"mAUROC_sp_max",
	"mAP_sp_max",
	"mAUROC_px",
	"mAUPRO_px",
]


def to_float(value):
	try:
		return float(value)
	except Exception:
		return None


def load_rows(path):
	with open(path, "r", encoding="utf-8") as f:
		return list(csv.DictReader(f))


def render(args):
	rows = load_rows(args.summary)
	by_run = defaultdict(dict)
	for row in rows:
		by_run[row["run"]][row["class"]] = row

	all_classes = sorted({row["class"] for row in rows if row["class"] and row["class"] != "Avg"})
	run_names = sorted(by_run.keys())
	lines = []
	lines.append("# MV-REC Categorized Ablation Report")
	lines.append("")
	lines.append("## Runs")
	lines.append("")
	for run in run_names:
		lines.append(f"- `{run}`")
	lines.append("")
	lines.append("## Avg Metrics")
	lines.append("")
	lines.append("| run | " + " | ".join(PRIMARY_METRICS) + " |")
	lines.append("| --- | " + " | ".join(["---"] * len(PRIMARY_METRICS)) + " |")
	for run in run_names:
		row = by_run[run].get("Avg") or {}
		values = [row.get(metric, row.get(f"{metric}_max", "")) for metric in PRIMARY_METRICS]
		lines.append("| " + run + " | " + " | ".join(values) + " |")

	lines.append("")
	lines.append("## Class-Wise Primary Metric")
	lines.append("")
	metric = args.class_metric
	lines.append(f"Primary class-wise metric: `{metric}`")
	lines.append("")
	lines.append("| class | " + " | ".join(run_names) + " |")
	lines.append("| --- | " + " | ".join(["---"] * len(run_names)) + " |")
	for cls_name in all_classes:
		values = []
		for run in run_names:
			row = by_run[run].get(cls_name, {})
			values.append(row.get(metric, row.get(f"{metric}_max", "")))
		lines.append("| " + cls_name + " | " + " | ".join(values) + " |")

	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
	print(f"saved: {out_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Render a Markdown report from MV-REC ablation summary CSV.")
	parser.add_argument("--summary", default="ablation/mvrec_ablation_summary.csv")
	parser.add_argument("--output", default="ablation/mvrec_ablation_report.md")
	parser.add_argument("--class-metric", default="mAUROC_sp_max")
	return parser.parse_args()


if __name__ == "__main__":
	render(parse_args())

