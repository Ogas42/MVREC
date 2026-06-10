import argparse
import csv
import json
from pathlib import Path


ABLATIONS = [
	{
		"name": "baseline",
		"category": "baseline",
		"config": "configs/mvad/mvad_realiad_split.py",
		"claim": "Original MVAD raw correlation selection.",
	},
	{
		"name": "plugin_skeleton",
		"category": "control",
		"config": "configs/mvad/mvad_realiad_mvrec_skeleton.py",
		"claim": "MV-REC insertion overhead with all calibration disabled.",
	},
	{
		"name": "query_veil",
		"category": "target_query_calibration",
		"config": "configs/mvad/mvad_realiad_mvrec_query_veil.py",
		"claim": "Adaptive target query veiling only.",
	},
	{
		"name": "load_only",
		"category": "support_load_calibration",
		"config": "configs/mvad/mvad_realiad_mvrec_load_only.py",
		"claim": "Support load penalty without reference deviation.",
	},
	{
		"name": "refdev_only",
		"category": "support_reference_calibration",
		"config": "configs/mvad/mvad_realiad_mvrec_refdev_only.py",
		"claim": "Support reference deviation penalty without load.",
	},
	{
		"name": "lrc",
		"category": "joint_load_reference_calibration",
		"config": "configs/mvad/mvad_realiad_mvrec_lrc.py",
		"claim": "Joint load-reference evidence calibration.",
	},
	{
		"name": "gate",
		"category": "context_injection_calibration",
		"config": "configs/mvad/mvad_realiad_mvrec_gate.py",
		"claim": "EvidenceGate context injection calibration only.",
	},
	{
		"name": "full_mvrec",
		"category": "full",
		"config": "configs/mvad/mvad_realiad_mvrec.py",
		"claim": "Full MV-REC: QueryVeil + LRC + EvidenceGate.",
	},
]


def command_for(entry, mode, gpus, extra_opts):
	prefix = f"CUDA_VISIBLE_DEVICES={gpus} " if gpus else ""
	opts = " ".join(extra_opts)
	return f"{prefix}python run.py -c {entry['config']} -m {mode} {opts}".strip()


def write_matrix(args):
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	rows = []
	for entry in ABLATIONS:
		row = dict(entry)
		row["train_command"] = command_for(entry, "train", args.gpus, args.extra_opts)
		row["test_command"] = command_for(entry, "test", args.gpus, args.extra_opts)
		rows.append(row)

	with open(out_dir / "mvrec_ablation_matrix.json", "w", encoding="utf-8") as f:
		json.dump(rows, f, indent=2)
	with open(out_dir / "mvrec_ablation_matrix.csv", "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)

	print(f"wrote {out_dir / 'mvrec_ablation_matrix.json'}")
	print(f"wrote {out_dir / 'mvrec_ablation_matrix.csv'}")
	for row in rows:
		print(f"{row['name']:<18} {row['category']:<36} {row['config']}")


def parse_args():
	parser = argparse.ArgumentParser(description="Generate MV-REC categorized ablation matrix.")
	parser.add_argument("--output-dir", default="ablation")
	parser.add_argument("--gpus", default="0")
	parser.add_argument("extra_opts", nargs="*", help="Optional trailing config overrides for all commands.")
	return parser.parse_args()


if __name__ == "__main__":
	write_matrix(parse_args())
