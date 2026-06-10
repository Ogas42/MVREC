import argparse
import csv
from pathlib import Path


FIELDS = ["name", "category", "class", "num_images", "loss_mean", "mAUROC_sp_max", "mAP_sp_max"]


def fmt(value):
	if value == "":
		return ""
	try:
		return f"{float(value):.4f}"
	except Exception:
		return value


def main(args):
	with open(args.input, "r", encoding="utf-8") as f:
		rows = list(csv.DictReader(f))
	lines = [
		"# MV-REC Limited Metric Proof",
		"",
		"This bounded run uses MVAD model, Real-IAD split data, anomaly-map computation, and Evaluator.run on a balanced OK/NG subset. It proves the metric pipeline, not final paper-quality performance.",
		"",
		"| " + " | ".join(FIELDS) + " |",
		"| " + " | ".join(["---"] * len(FIELDS)) + " |",
	]
	for row in rows:
		lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in FIELDS) + " |")
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text("\n".join(lines) + "\n", encoding="utf-8")
	print(f"saved: {out}")


def parse_args():
	parser = argparse.ArgumentParser(description="Render limited metric CSV to Markdown.")
	parser.add_argument("--input", default="ablation/mvrec_limited_metrics.csv")
	parser.add_argument("--output", default="ablation/mvrec_limited_metric_report.md")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())

