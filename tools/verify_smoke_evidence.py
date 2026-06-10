import argparse
import csv
import json
from pathlib import Path


def f(row, key):
	value = row.get(key, "")
	if value == "":
		return None
	return float(value)


def require(cond, msg, failures):
	if not cond:
		failures.append(msg)


def main(args):
	with open(args.input, "r", encoding="utf-8") as fobj:
		rows = {row["name"]: row for row in csv.DictReader(fobj)}
	failures = []
	required = ["baseline", "plugin_skeleton", "query_veil", "load_only", "refdev_only", "lrc", "gate", "full_mvrec"]
	for name in required:
		require(name in rows, f"missing run {name}", failures)
	if failures:
		raise SystemExit("\n".join(failures))

	require(f(rows["baseline"], "diag_query_mask_mean") is None, "baseline should not emit MV-REC diagnostics", failures)
	require(f(rows["plugin_skeleton"], "diag_query_mask_mean") == 0.0, "skeleton query mask should be 0", failures)
	require(f(rows["plugin_skeleton"], "diag_overuse_mean") == 0.0, "skeleton overuse should be 0", failures)
	require(f(rows["plugin_skeleton"], "diag_gate_mean") == 1.0, "skeleton gate should be 1", failures)

	require((f(rows["query_veil"], "diag_query_mask_mean") or 0) > args.eps, "query_veil should activate query mask", failures)
	require(f(rows["query_veil"], "diag_overuse_mean") == 0.0, "query_veil should not activate overuse", failures)
	require(f(rows["query_veil"], "diag_gate_mean") == 1.0, "query_veil gate should be 1", failures)

	require((f(rows["load_only"], "diag_overuse_mean") or 0) > args.eps, "load_only should activate overuse", failures)
	require(f(rows["load_only"], "diag_query_mask_mean") == 0.0, "load_only query mask should be 0", failures)
	require(f(rows["load_only"], "diag_gate_mean") == 1.0, "load_only gate should be 1", failures)

	require(f(rows["refdev_only"], "diag_overuse_mean") == 0.0, "refdev_only should not activate load overuse", failures)
	require((f(rows["refdev_only"], "diag_support_dev_mean") or 0) > args.eps, "refdev_only should expose support deviation", failures)

	require((f(rows["lrc"], "diag_overuse_mean") or 0) > args.eps, "lrc should activate overuse", failures)
	require(f(rows["lrc"], "diag_gate_mean") == 1.0, "lrc gate should be 1", failures)

	require((f(rows["gate"], "diag_gate_mean") or 1.0) < 1.0, "gate should reduce context gate below 1", failures)
	require(f(rows["gate"], "diag_query_mask_mean") == 0.0, "gate query mask should be 0", failures)
	require(f(rows["gate"], "diag_overuse_mean") == 0.0, "gate overuse should be 0", failures)

	require((f(rows["full_mvrec"], "diag_query_mask_mean") or 0) > args.eps, "full should activate query mask", failures)
	require((f(rows["full_mvrec"], "diag_overuse_mean") or 0) > args.eps, "full should activate overuse", failures)
	require((f(rows["full_mvrec"], "diag_gate_mean") or 1.0) < 1.0, "full should reduce context gate below 1", failures)

	out = {
		"input": args.input,
		"checks": len(required),
		"status": "pass" if not failures else "fail",
		"failures": failures,
	}
	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
	if failures:
		raise SystemExit("\n".join(failures))
	print(json.dumps(out, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Verify MV-REC smoke evidence matches categorized ablation semantics.")
	parser.add_argument("--input", default="ablation/mvrec_ablation_smoke.csv")
	parser.add_argument("--output", default="ablation/mvrec_ablation_smoke_verify.json")
	parser.add_argument("--eps", type=float, default=1e-6)
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())

