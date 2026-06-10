import argparse
import csv
from pathlib import Path


FIELDS = [
	"name",
	"category",
	"loss_mean",
	"diag_query_mask_mean",
	"diag_overuse_mean",
	"diag_gate_mean",
	"diag_support_dev_mean",
	"classes_seen",
]


def cell(row, field):
	value = row.get(field, "")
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
		"# MV-REC Ablation Smoke Evidence",
		"",
		"This report proves that each categorized ablation config executes a forward/backward batch and exposes the expected diagnostics. It is not a replacement for full 100-epoch metric runs.",
		"",
		"| " + " | ".join(FIELDS) + " |",
		"| " + " | ".join(["---"] * len(FIELDS)) + " |",
	]
	for row in rows:
		lines.append("| " + " | ".join(cell(row, field) for field in FIELDS) + " |")
	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
	print(f"saved: {out_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Render MV-REC ablation smoke CSV to Markdown.")
	parser.add_argument("--input", default="ablation/mvrec_ablation_smoke.csv")
	parser.add_argument("--output", default="ablation/mvrec_ablation_smoke_report.md")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())

