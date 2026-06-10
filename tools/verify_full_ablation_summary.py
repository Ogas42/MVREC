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


REQUIRED_METRICS = [
	"mAUROC_sa_max",
	"mAP_sa_max",
	"mAUROC_sp_max",
	"mAP_sp_max",
	"mAUROC_px",
	"mAUPRO_px",
]


def is_number(value):
	try:
		float(value)
		return True
	except Exception:
		return False


def main(args):
	with open(args.input, "r", encoding="utf-8") as f:
		rows = list(csv.DictReader(f))
	failures = []
	classes = {row["class"] for row in rows if row.get("class") and row.get("class") != "Avg"}
	seen_runs = {row["run"] for row in rows}
	for run in sorted(EXPECTED_RUNS):
		if run not in seen_runs:
			failures.append(f"missing run: {run}")
	for run in sorted(seen_runs - EXPECTED_RUNS):
		failures.append(f"unexpected run: {run}")
	for run in sorted(EXPECTED_RUNS):
		run_classes = {row["class"] for row in rows if row.get("run") == run and row.get("class") != "Avg"}
		missing = classes - run_classes
		for cls_name in sorted(missing):
			failures.append(f"missing class row: {run}/{cls_name}")
	for row in rows:
		for metric in REQUIRED_METRICS:
			value = row.get(metric) or row.get(f"{metric}_max", "")
			if not is_number(value):
				failures.append(f"non-numeric {metric}: {row.get('run')}/{row.get('class')} -> {value!r}")
	status = {
		"input": args.input,
		"status": "pass" if not failures else "fail",
		"rows": len(rows),
		"runs": sorted(seen_runs),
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
	parser = argparse.ArgumentParser(description="Verify complete MV-REC full ablation summary coverage.")
	parser.add_argument("--input", default="ablation/mvrec_ablation_summary.csv")
	parser.add_argument("--output", default="ablation/mvrec_ablation_summary_verify.json")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
