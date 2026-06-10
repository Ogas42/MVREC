import argparse
import hashlib
import json
from pathlib import Path


RELATIVE_PAIRS = [
	("model/mvrec_plugin.py", "model/mvrec_plugin.py"),
	("model/mvad_mvrec.py", "model/mvad_mvrec.py"),
	("data_realiad_mv_split.py", "data/realiad_mv_split.py"),
]

CONFIG_GLOB = "configs/mvad/mvad_realiad_mvrec*.py"


def sha256(path: Path) -> str:
	h = hashlib.sha256()
	with open(path, "rb") as f:
		for chunk in iter(lambda: f.read(1024 * 1024), b""):
			h.update(chunk)
	return h.hexdigest()


def check_pair(mvrec_root: Path, mvad_root: Path, mvrec_rel: str, mvad_rel: str):
	src = mvrec_root / mvrec_rel
	dst = mvad_root / mvad_rel
	row = {
		"mvrec": str(src),
		"mvad": str(dst),
		"mvrec_exists": src.exists(),
		"mvad_exists": dst.exists(),
	}
	if src.exists():
		row["mvrec_sha256"] = sha256(src)
	if dst.exists():
		row["mvad_sha256"] = sha256(dst)
	row["status"] = "pass" if row.get("mvrec_sha256") == row.get("mvad_sha256") and src.exists() and dst.exists() else "fail"
	return row


def main(args):
	mvrec_root = Path(args.mvrec_root).resolve()
	mvad_root = Path(args.mvad_root).resolve()
	rows = [check_pair(mvrec_root, mvad_root, src, dst) for src, dst in RELATIVE_PAIRS]
	mvrec_cfgs = {path.name: path for path in (mvrec_root / "configs" / "mvad").glob("mvad_realiad_mvrec*.py")}
	mvad_cfgs = {path.name: path for path in (mvad_root / "configs" / "mvad").glob("mvad_realiad_mvrec*.py")}
	for name in sorted(set(mvrec_cfgs) | set(mvad_cfgs)):
		src = mvrec_cfgs.get(name)
		dst = mvad_cfgs.get(name)
		row = {
			"mvrec": "" if src is None else str(src),
			"mvad": "" if dst is None else str(dst),
			"mvrec_exists": src is not None and src.exists(),
			"mvad_exists": dst is not None and dst.exists(),
		}
		if src is not None and src.exists():
			row["mvrec_sha256"] = sha256(src)
		if dst is not None and dst.exists():
			row["mvad_sha256"] = sha256(dst)
		row["status"] = "pass" if row.get("mvrec_sha256") == row.get("mvad_sha256") and row["mvrec_exists"] and row["mvad_exists"] else "fail"
		rows.append(row)
	status = {
		"status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
		"mvrec_root": str(mvrec_root),
		"mvad_root": str(mvad_root),
		"checks": rows,
		"failures": [row for row in rows if row["status"] != "pass"],
	}
	out = Path(args.output)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(status, indent=2), encoding="utf-8")
	print(json.dumps(status, indent=2))
	if status["status"] != "pass":
		raise SystemExit("MV-REC install sync check failed.")


def parse_args():
	parser = argparse.ArgumentParser(description="Check that MVREC plugin files match the installed MVAD copies.")
	parser.add_argument("--mvrec-root", default=r"F:\baseline\MVREC")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_install_sync.json")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
