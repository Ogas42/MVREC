import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch


SCALES = [
	{"scale": 0, "d_model": 64, "n_win": 14, "height": 64, "width": 64},
	{"scale": 1, "d_model": 128, "n_win": 9, "height": 32, "width": 32},
	{"scale": 2, "d_model": 256, "n_win": 6, "height": 16, "width": 16},
]


def make_skeleton_cfg():
	return Namespace(
		no_reference_mode=True,
		use_query_veil=False,
		use_lrc=False,
		use_load=False,
		use_reference_deviation=False,
		use_gate=False,
		use_random_mask=False,
		detach_window_selection=True,
		use_key_projection=False,
		collect_diagnostics=True,
	)


def main(args):
	mvad_root = Path(args.mvad_root).resolve()
	if not mvad_root.exists():
		raise FileNotFoundError(f"MVAD root not found: {mvad_root}")
	sys.path.insert(0, str(mvad_root))

	from model.mvad import MVAS
	from model.mvrec_plugin import MVREC_MVAS

	torch.manual_seed(args.seed)
	rows = []
	failures = []
	for spec in SCALES:
		d_model = spec["d_model"]
		n_win = spec["n_win"]
		height = spec["height"]
		width = spec["width"]
		base = MVAS(d_model=d_model, n_win=n_win, num_heads=8, topk=args.topk).eval()
		plug = MVREC_MVAS(
			d_model=d_model,
			n_win=n_win,
			num_heads=8,
			topk=args.topk,
			scale_id=spec["scale"],
			mvrec_cfg=make_skeleton_cfg(),
		).eval()
		cv_feature = torch.randn(args.batch_size, height, width, d_model)
		mv_feature = torch.randn(args.batch_size, 4, height, width, d_model)
		pos_embed = torch.randn(args.batch_size, height, width, d_model)
		with torch.no_grad():
			base_out = base(cv_feature + pos_embed, mv_feature)
			plug_out = plug(
				cv_feature=cv_feature,
				mv_feature=mv_feature,
				pos_embed=pos_embed,
				scale_id=spec["scale"],
				view_id=0,
				support_view_ids=[1, 2, 3, 4],
			)
		max_abs_diff = float((base_out - plug_out).abs().max().item())
		row = {
			"scale": spec["scale"],
			"d_model": d_model,
			"n_win": n_win,
			"shape": list(plug_out.shape),
			"max_abs_diff": max_abs_diff,
			"threshold": args.threshold,
			"status": "pass" if max_abs_diff <= args.threshold else "fail",
		}
		rows.append(row)
		if row["status"] != "pass":
			failures.append(
				f"scale{spec['scale']} max_abs_diff={max_abs_diff} exceeds threshold={args.threshold}"
			)

	status = {
		"status": "pass" if not failures else "fail",
		"mvad_root": str(mvad_root),
		"seed": args.seed,
		"batch_size": args.batch_size,
		"checks": rows,
		"failures": failures,
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(status, indent=2), encoding="utf-8")
	print(json.dumps(status, indent=2))
	if failures:
		raise SystemExit("\n".join(failures))


def parse_args():
	parser = argparse.ArgumentParser(
		description="Verify that MV-REC skeleton mode is numerically identical to original MVAD MVAS."
	)
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_skeleton_parity.json")
	parser.add_argument("--seed", type=int, default=7)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--topk", type=int, default=4)
	parser.add_argument("--threshold", type=float, default=1e-6)
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
