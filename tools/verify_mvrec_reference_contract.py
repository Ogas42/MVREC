import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path


def model_cfgs(mvad_root: Path):
	model_t = Namespace(
		name="timm_resnet34",
		kwargs=dict(
			pretrained=False,
			checkpoint_path=str(mvad_root / "model" / "pretrain" / "resnet34-43635321.pth"),
			strict=False,
			features_only=True,
			out_indices=[1, 2, 3],
		),
	)
	model_s = Namespace(
		name="de_resnet34",
		kwargs=dict(pretrained=False, checkpoint_path="", strict=False),
	)
	return model_t, model_s


def main(args):
	mvad_root = Path(args.mvad_root).resolve()
	sys.path.insert(0, str(mvad_root))
	from model.mvad import MVAD
	from model.mvad_mvrec import MVREC_MVAD, mvad_mvrec

	model_t, model_s = model_cfgs(mvad_root)
	checks = []
	failures = []

	try:
		model = mvad_mvrec(
			pretrained=False,
			use_mvrec=False,
			model_t=model_t,
			model_s=model_s,
			mvrec_ref_path=None,
			mvrec=None,
			mvrec_class_aware=False,
		)
		ok = isinstance(model, MVAD) and not isinstance(model, MVREC_MVAD)
		checks.append(
			{
				"name": "use_mvrec_false_no_reference_returns_original_mvad",
				"status": "pass" if ok else "fail",
				"type": type(model).__name__,
			}
		)
		if not ok:
			failures.append(f"use_mvrec=False returned {type(model).__name__}, expected original MVAD")
	except Exception as exc:
		checks.append(
			{
				"name": "use_mvrec_false_no_reference_returns_original_mvad",
				"status": "fail",
				"error": repr(exc),
			}
		)
		failures.append(f"use_mvrec=False raised unexpectedly: {type(exc).__name__}: {repr(exc)}")

	try:
		mvad_mvrec(
			pretrained=False,
			use_mvrec=True,
			model_t=model_t,
			model_s=model_s,
			mvrec_ref_path=None,
			mvrec=None,
			mvrec_class_aware=False,
		)
		checks.append(
			{
				"name": "use_mvrec_true_missing_reference_raises",
				"status": "fail",
				"error": "",
			}
		)
		failures.append("use_mvrec=True with mvrec_ref_path=None did not raise")
	except FileNotFoundError as exc:
		msg = str(exc)
		ok = "MV-REC requires mvrec_ref_path" in msg and "precompute_mvrec_ref.py" in msg
		checks.append(
			{
				"name": "use_mvrec_true_missing_reference_raises",
				"status": "pass" if ok else "fail",
				"error": msg,
			}
		)
		if not ok:
			failures.append(f"use_mvrec=True missing-ref error was not explicit enough: {msg}")
	except Exception as exc:
		checks.append(
			{
				"name": "use_mvrec_true_missing_reference_raises",
				"status": "fail",
				"error": repr(exc),
			}
		)
		failures.append(f"use_mvrec=True missing-ref raised wrong exception: {type(exc).__name__}: {repr(exc)}")

	status = {
		"status": "pass" if not failures else "fail",
		"mvad_root": str(mvad_root),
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
	parser = argparse.ArgumentParser(description="Verify MV-REC reference/fallback contract.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_reference_contract.json")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
