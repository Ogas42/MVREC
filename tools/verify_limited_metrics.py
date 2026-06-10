import argparse
import csv
import json
from pathlib import Path


EXPECTED_RUNS = {
	"baseline",
	"plugin_skeleton",
	"query_veil",
	"load_only",
	"refdev_only",
	"lrc",
	"gate",
	"full_mvrec",
}


def is_number(value):
	try:
		float(value)
		return True
	except Exception:
		return False


def main(args):
	with open(args.input, "r", encoding="utf-8") as f:
		rows = list(csv.DictReader(f))
	classes = set(args.classes)
	failures = []
	seen = {(row["name"], row["class"]) for row in rows}
	for run in EXPECTED_RUNS:
		for cls in classes:
			if (run, cls) not in seen:
				failures.append(f"missing row: {run}/{cls}")
	for row in rows:
		if row["name"] not in EXPECTED_RUNS:
			failures.append(f"unexpected run: {row['name']}")
		if row["class"] not in classes:
			failures.append(f"unexpected class: {row['class']}")
		for metric in ["mAUROC_sp_max", "mAP_sp_max", "loss_mean"]:
			if not is_number(row.get(metric, "")):
				failures.append(f"non-numeric {metric}: {row['name']}/{row['class']} -> {row.get(metric, '')}")
		if int(float(row.get("num_images", 0))) < 10:
			failures.append(f"too few images: {row['name']}/{row['class']} -> {row.get('num_images')}")
	status = {
		"input": args.input,
		"status": "pass" if not failures else "fail",
		"rows": len(rows),
		"expected_rows": len(EXPECTED_RUNS) * len(classes),
		"classes": sorted(classes),
		"failures": failures,
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(status, indent=2), encoding="utf-8")
	if failures:
		raise SystemExit("\n".join(failures))
	print(json.dumps(status, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Verify bounded class-wise MV-REC metric table.")
	parser.add_argument("--input", default="ablation/limited_3class/mvrec_limited_metrics.csv")
	parser.add_argument("--output", default="ablation/limited_3class/mvrec_limited_metrics_verify.json")
	parser.add_argument("--classes", nargs="*", default=["audiojack", "pcb", "zipper"])
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())

