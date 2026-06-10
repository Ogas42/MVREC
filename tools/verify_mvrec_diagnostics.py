import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch


SPECS = [
	{"scale": 0, "d_model": 64, "n_win": 14, "height": 64, "width": 64, "p": 196},
	{"scale": 1, "d_model": 128, "n_win": 9, "height": 32, "width": 32, "p": 81},
	{"scale": 2, "d_model": 256, "n_win": 6, "height": 16, "width": 16, "p": 36},
]

REQUIRED_KEYS = [
	"target_dev",
	"adaptive_mask",
	"query_mask",
	"support_dev",
	"load",
	"overuse",
	"score_raw",
	"score_calibrated",
	"topk_index",
	"gate",
]


def cfg():
	return Namespace(
		no_reference_mode=True,
		use_query_veil=True,
		use_lrc=True,
		use_load=True,
		use_reference_deviation=True,
		use_gate=True,
		use_random_mask=False,
		detach_window_selection=True,
		collect_diagnostics=True,
		gamma=10.0,
		veil_tau=0.3,
		random_mask_ratio=0.0,
		lambda_lrc=0.5,
		rho=1.5,
		temperature=1.0,
		detach_calibration=True,
	)


def expected_shapes(batch_size, spec, topk):
	p = spec["p"]
	sp = 4 * p
	return {
		"target_dev": [batch_size, p, 1],
		"adaptive_mask": [batch_size, p, 1],
		"query_mask": [batch_size, p, 1],
		"support_dev": [batch_size, sp],
		"load": [batch_size, sp],
		"overuse": [batch_size, sp],
		"score_raw": [batch_size, p, sp],
		"score_calibrated": [batch_size, p, sp],
		"topk_index": [batch_size, p, topk],
		"gate": [batch_size, p, 1],
	}


def main(args):
	mvad_root = Path(args.mvad_root).resolve()
	sys.path.insert(0, str(mvad_root))
	from model.mvrec_plugin import MVREC_MVAS

	torch.manual_seed(args.seed)
	checks = []
	failures = []
	for spec in SPECS:
		module = MVREC_MVAS(
			d_model=spec["d_model"],
			n_win=spec["n_win"],
			num_heads=8,
			topk=args.topk,
			scale_id=spec["scale"],
			mvrec_cfg=cfg(),
		).eval()
		module.set_collect_diagnostics(True)
		cv = torch.randn(args.batch_size, spec["height"], spec["width"], spec["d_model"])
		mv = torch.randn(args.batch_size, 4, spec["height"], spec["width"], spec["d_model"])
		pos = torch.randn(args.batch_size, spec["height"], spec["width"], spec["d_model"])
		with torch.no_grad():
			out = module(
				cv_feature=cv,
				mv_feature=mv,
				pos_embed=pos,
				scale_id=spec["scale"],
				view_id=0,
				support_view_ids=[1, 2, 3, 4],
			)
		diag = module.last_diag
		exp = expected_shapes(args.batch_size, spec, args.topk)
		scale_check = {
			"scale": spec["scale"],
			"output_shape": list(out.shape),
			"diag": {},
		}
		if list(out.shape) != [args.batch_size, spec["height"], spec["width"], spec["d_model"]]:
			failures.append(f"scale{spec['scale']} output shape mismatch: {list(out.shape)}")
		for key in REQUIRED_KEYS:
			if key not in diag:
				failures.append(f"scale{spec['scale']} missing diagnostic key: {key}")
				scale_check["diag"][key] = {"status": "missing"}
				continue
			shape = list(diag[key].shape)
			ok = shape == exp[key]
			scale_check["diag"][key] = {
				"shape": shape,
				"expected": exp[key],
				"status": "pass" if ok else "fail",
			}
			if not ok:
				failures.append(f"scale{spec['scale']} {key} shape {shape} != {exp[key]}")
		checks.append(scale_check)
	status = {
		"status": "pass" if not failures else "fail",
		"mvad_root": str(mvad_root),
		"seed": args.seed,
		"batch_size": args.batch_size,
		"topk": args.topk,
		"checks": checks,
		"failures": failures,
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(status, indent=2), encoding="utf-8")
	print(json.dumps(status, indent=2))
	if failures:
		raise SystemExit("\n".join(failures))


def parse_args():
	parser = argparse.ArgumentParser(description="Verify MVREC_MVAS runtime diagnostics keys and shapes.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_diagnostics_verify.json")
	parser.add_argument("--seed", type=int, default=11)
	parser.add_argument("--batch-size", type=int, default=2)
	parser.add_argument("--topk", type=int, default=4)
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
