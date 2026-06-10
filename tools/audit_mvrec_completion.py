import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


CORE_CLASSES = [
	"ReferenceBank",
	"QueryVeil",
	"LoadReferenceCalibration",
	"MVRECSelector",
	"EvidenceGate",
	"MVREC_MVAS",
]

ORIGINAL_MVAD_CLASSES = ["TopK", "KVG", "MVAS", "MID_LAYER", "MVAD"]

EXPECTED_CONFIGS = {
	"baseline": "mvad_realiad_split.py",
	"plugin_skeleton": "mvad_realiad_mvrec_skeleton.py",
	"query_veil": "mvad_realiad_mvrec_query_veil.py",
	"load_only": "mvad_realiad_mvrec_load_only.py",
	"refdev_only": "mvad_realiad_mvrec_refdev_only.py",
	"lrc": "mvad_realiad_mvrec_lrc.py",
	"gate": "mvad_realiad_mvrec_gate.py",
	"full_mvrec": "mvad_realiad_mvrec.py",
}

EXPECTED_SWITCHES = {
	"plugin_skeleton": {
		"use_query_veil": False,
		"use_lrc": False,
		"use_load": False,
		"use_reference_deviation": False,
		"use_gate": False,
		"use_random_mask": False,
	},
	"query_veil": {
		"use_query_veil": True,
		"use_lrc": False,
		"use_load": False,
		"use_reference_deviation": False,
		"use_gate": False,
	},
	"load_only": {
		"use_query_veil": False,
		"use_lrc": True,
		"use_load": True,
		"use_reference_deviation": False,
		"use_gate": False,
	},
	"refdev_only": {
		"use_query_veil": False,
		"use_lrc": True,
		"use_load": False,
		"use_reference_deviation": True,
		"use_gate": False,
	},
	"lrc": {
		"use_query_veil": False,
		"use_lrc": True,
		"use_load": True,
		"use_reference_deviation": True,
		"use_gate": False,
	},
	"gate": {
		"use_query_veil": False,
		"use_lrc": False,
		"use_load": False,
		"use_reference_deviation": False,
		"use_gate": True,
	},
	"full_mvrec": {
		"use_query_veil": True,
		"use_lrc": True,
		"use_load": True,
		"use_reference_deviation": True,
		"use_gate": True,
		"use_random_mask": False,
	},
}

REQUIRED_DIAG_KEYS = [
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

EXPECTED_REF_SHAPES = {
	0: [5, 196, 64],
	1: [5, 81, 128],
	2: [5, 36, 256],
}

FORBIDDEN_MVREC_PATHS = [
	"trainer",
	"loss",
	"optim",
	"util/metric.py",
	"model/mvad.py",
	"run.py",
]


def read_text(path: Path) -> str:
	if not path.exists():
		return ""
	return path.read_text(encoding="utf-8", errors="ignore")


def check(condition: bool, name: str, evidence: Any = None, severity: str = "required") -> Dict[str, Any]:
	status = "pass" if condition else ("incomplete" if severity == "pending" else "fail")
	return {"name": name, "status": status, "evidence": evidence}


def extract_class_names(source: str) -> List[str]:
	try:
		tree = ast.parse(source)
	except SyntaxError:
		return []
	return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


def extract_switch_assignments(source: str) -> Dict[str, bool]:
	assignments: Dict[str, bool] = {}
	pattern = re.compile(r'mvrec"\]\.(use_[A-Za-z0-9_]+)\s*=\s*(True|False)')
	for key, value in pattern.findall(source):
		assignments[key] = value == "True"
	return assignments


def json_status(path: Path) -> Tuple[str, Any]:
	if not path.exists():
		return "missing", None
	try:
		data = json.loads(read_text(path))
	except json.JSONDecodeError as exc:
		return "invalid", str(exc)
	if isinstance(data, list):
		return "list", data
	if not isinstance(data, dict):
		return type(data).__name__, data
	return str(data.get("status", "missing_status")), data


def load_ref_shapes(ref_path: Path) -> Dict[int, List[int]]:
	import torch

	obj = torch.load(ref_path, map_location="cpu")
	if isinstance(obj, dict) and "refs" in obj:
		obj = obj["refs"]
	if isinstance(obj, dict) and "global" in obj:
		obj = obj["global"]
	shapes = {}
	for key, value in obj.items():
		try:
			scale = int(key)
		except Exception:
			scale = key
		if scale in EXPECTED_REF_SHAPES:
			shapes[scale] = list(value.shape)
	return shapes


def audit_source(mvrec_root: Path, mvad_root: Path) -> List[Dict[str, Any]]:
	results = []
	plugin = mvrec_root / "model" / "mvrec_plugin.py"
	shim = mvrec_root / "model" / "mvad_mvrec.py"
	orig_mvad = mvad_root / "model" / "mvad.py"
	plugin_src = read_text(plugin)
	shim_src = read_text(shim)
	orig_src = read_text(orig_mvad)

	classes = set(extract_class_names(plugin_src))
	orig_classes = set(extract_class_names(orig_src))
	for cls_name in CORE_CLASSES:
		results.append(check(cls_name in classes, f"core class exists: {cls_name}", str(plugin)))
	for cls_name in ORIGINAL_MVAD_CLASSES:
		results.append(check(cls_name in orig_classes, f"original MVAD class still exists: {cls_name}", str(orig_mvad)))

	results.append(
		check(
			"return mvad(pretrained=pretrained" in shim_src and "if not use_mvrec" in shim_src,
			"use_mvrec=False returns original MVAD builder",
			str(shim),
		)
	)
	results.append(
		check(
			"from model.mvad import MID_LAYER, MVAD, mvad" in shim_src
			and "class MVREC_MID_LAYER(MID_LAYER)" in shim_src,
			"MVREC shim subclasses MID_LAYER and keeps original MVAD available",
			str(shim),
		)
	)
	for key in REQUIRED_DIAG_KEYS:
		results.append(check(re.search(rf'["\']{key}["\']', plugin_src) is not None, f"diagnostic key present: {key}", str(plugin)))
	results.append(check("score_raw - self.lambda_lrc * penalty.unsqueeze(1)" in plugin_src, "LRC subtracts load-reference penalty from raw score", str(plugin)))
	results.append(check("target_dev.detach()" in plugin_src, "QueryVeil mask uses detached target deviation", str(plugin)))
	results.append(check("penalty = penalty.detach()" in plugin_src, "calibration penalty can detach", str(plugin)))
	results.append(check("out_win = out_win * gate.unsqueeze(2)" in plugin_src, "EvidenceGate gates only cross-view context", str(plugin)))
	return results


def iter_text_files(path: Path):
	if path.is_file():
		yield path
		return
	for child in path.rglob("*.py"):
		if "__pycache__" not in child.parts:
			yield child


def audit_no_forbidden_integration(mvad_root: Path) -> List[Dict[str, Any]]:
	results = []
	pattern = re.compile(r"mvrec|MVREC|use_mvrec|mvrec_ref", re.IGNORECASE)
	for rel in FORBIDDEN_MVREC_PATHS:
		path = mvad_root / rel
		matches = []
		if path.exists():
			for text_file in iter_text_files(path):
				text = read_text(text_file)
				if pattern.search(text):
					matches.append(str(text_file))
		results.append(
			check(
				not matches,
				f"MV-REC does not touch forbidden integration surface: {rel}",
				{"path": str(path), "matches": matches},
			)
		)
	return results


def audit_configs(mvrec_root: Path, mvad_root: Path) -> List[Dict[str, Any]]:
	results = []
	for repo_root, label in [(mvrec_root, "MVREC"), (mvad_root, "MVAD")]:
		cfg_dir = repo_root / "configs" / "mvad"
		for run, filename in EXPECTED_CONFIGS.items():
			path = cfg_dir / filename
			results.append(check(path.exists(), f"{label} config exists: {run}", str(path)))
			if not path.exists() or run == "baseline":
				continue
			src = read_text(path)
			assignments = extract_switch_assignments(src)
			expected = EXPECTED_SWITCHES.get(run, {})
			if run == "full_mvrec":
				base_src = read_text(cfg_dir / filename)
				results.append(check("use_mvrec=True" in base_src, f"{label} full config enables use_mvrec", str(path)))
			for key, value in expected.items():
				if run == "full_mvrec":
					condition = f"{key}={value}" in src
				else:
					condition = assignments.get(key) == value
				results.append(check(condition, f"{label} {run} switch {key}={value}", str(path)))
	return results


def audit_reference(mvrec_root: Path, mvad_root: Path) -> List[Dict[str, Any]]:
	results = []
	for ref_path in [
		mvrec_root / "refs" / "realiad_mvrec_ref.pt",
		mvad_root / "refs" / "realiad_mvrec_ref.pt",
	]:
		if not ref_path.exists():
			results.append(check(False, "reference bank exists", str(ref_path)))
			continue
		try:
			shapes = load_ref_shapes(ref_path)
		except Exception as exc:
			results.append(check(False, "reference bank loadable", {"path": str(ref_path), "error": str(exc)}))
			continue
		results.append(check(shapes == EXPECTED_REF_SHAPES, "reference bank shapes match expected view-window descriptors", {"path": str(ref_path), "shapes": shapes}))
	log = read_text(mvrec_root / "refs" / "precompute_full.log")
	results.append(check("processed 7293/7293 normal samples" in log, "full reference precompute processed all normal samples", "refs/precompute_full.log"))
	return results


def audit_evidence(mvrec_root: Path) -> List[Dict[str, Any]]:
	results = []
	evidence_files = [
		("install sync", mvrec_root / "ablation" / "mvrec_install_sync.json", "required"),
		("reference contract", mvrec_root / "ablation" / "mvrec_reference_contract.json", "required"),
		("runtime diagnostics", mvrec_root / "ablation" / "mvrec_diagnostics_verify.json", "required"),
		("skeleton parity", mvrec_root / "ablation" / "mvrec_skeleton_parity.json", "required"),
		("smoke evidence", mvrec_root / "ablation" / "mvrec_ablation_smoke_verify.json", "required"),
		("limited 3-class metrics", mvrec_root / "ablation" / "limited_3class" / "mvrec_limited_metrics_verify.json", "required"),
		("full 8-run ablation metrics", mvrec_root / "ablation" / "mvrec_ablation_summary_verify.json", "pending"),
	]
	for label, path, severity in evidence_files:
		status, data = json_status(path)
		results.append(check(status == "pass", f"{label} verifier pass", {"path": str(path), "status": status, "data": data}, severity=severity))
	return results


def audit_live_status(mvrec_root: Path) -> List[Dict[str, Any]]:
	results = []
	status_path = mvrec_root / "ablation" / "full_run_logs" / "mvrec_full_live_status.json"
	if not status_path.exists():
		results.append(check(False, "live full-run status exists", str(status_path), severity="pending"))
		return results
	status, data = json_status(status_path)
	if not isinstance(data, list):
		results.append(check(False, "live full-run status is list", {"path": str(status_path), "status": status}, severity="pending"))
		return results
	by_name = {row.get("name"): row for row in data}
	baseline = by_name.get("baseline", {})
	results.append(
		check(
			baseline.get("state") in {"running", "complete", "done"} or bool(baseline.get("has_metric")),
			"full-run baseline is active or complete",
			baseline,
			severity="pending",
		)
	)
	completed = [name for name, row in by_name.items() if row.get("has_metric") or row.get("state") in {"complete", "done"}]
	results.append(
		check(
			len(completed) == len(EXPECTED_CONFIGS),
			"all 8 full ablation runs have final metrics",
			{"completed": completed, "expected": sorted(EXPECTED_CONFIGS)},
			severity="pending",
		)
	)
	return results


def audit_queue_readiness(mvrec_root: Path) -> List[Dict[str, Any]]:
	results = []
	path = mvrec_root / "ablation" / "full_run_logs" / "mvrec_queue_readiness.json"
	status, data = json_status(path)
	results.append(
		check(
			status == "pass",
			"queue readiness check pass",
			{"path": str(path), "status": status, "data": data},
			severity="pending",
		)
	)
	if isinstance(data, dict):
		results.append(
			check(
				bool(data.get("queue_running")),
				"remaining-run queue process is running",
				data,
				severity="pending",
			)
		)
		results.append(
			check(
				data.get("full_runner_is_baseline_full_only") is True,
				"active direct runner is limited to baseline/full_mvrec",
				data,
				severity="pending",
			)
		)
	return results


def group_status(results: List[Dict[str, Any]]) -> str:
	statuses = {row["status"] for row in results}
	if "fail" in statuses:
		return "fail"
	if "incomplete" in statuses:
		return "incomplete"
	return "pass"


def render_markdown(report: Dict[str, Any]) -> str:
	lines = ["# MV-REC Completion Audit", ""]
	lines.append(f"Overall status: `{report['overall_status']}`")
	lines.append("")
	for section in report["sections"]:
		lines.append(f"## {section['name']}")
		lines.append(f"Status: `{section['status']}`")
		lines.append("")
		for row in section["checks"]:
			lines.append(f"- `{row['status']}` {row['name']}")
		lines.append("")
	return "\n".join(lines)


def main(args):
	mvrec_root = Path(args.mvrec_root).resolve()
	mvad_root = Path(args.mvad_root).resolve()
	sections = [
		{"name": "source", "checks": audit_source(mvrec_root, mvad_root)},
		{"name": "no_forbidden_integration", "checks": audit_no_forbidden_integration(mvad_root)},
		{"name": "configs", "checks": audit_configs(mvrec_root, mvad_root)},
		{"name": "reference", "checks": audit_reference(mvrec_root, mvad_root)},
		{"name": "evidence", "checks": audit_evidence(mvrec_root)},
		{"name": "live_full_run", "checks": audit_live_status(mvrec_root)},
		{"name": "queue_readiness", "checks": audit_queue_readiness(mvrec_root)},
	]
	for section in sections:
		section["status"] = group_status(section["checks"])
	overall = group_status([{"status": section["status"]} for section in sections])
	report = {
		"overall_status": overall,
		"mvrec_root": str(mvrec_root),
		"mvad_root": str(mvad_root),
		"sections": sections,
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(report, indent=2), encoding="utf-8")
	if args.markdown_output:
		md = Path(args.markdown_output)
		md.parent.mkdir(parents=True, exist_ok=True)
		md.write_text(render_markdown(report), encoding="utf-8")
	print(json.dumps({"overall_status": overall, "output": str(out), "markdown_output": args.markdown_output}, indent=2))
	if overall == "fail":
		raise SystemExit("MV-REC audit failed. Inspect the JSON report for details.")


def parse_args():
	parser = argparse.ArgumentParser(description="Audit MV-REC plugin implementation and ablation proof status.")
	parser.add_argument("--mvrec-root", default=r"F:\baseline\MVREC")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.json")
	parser.add_argument("--markdown-output", default=r"F:\baseline\MVREC\ablation\mvrec_completion_audit.md")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
