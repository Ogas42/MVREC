import argparse
import os
import shutil
from pathlib import Path


def copy_file(src: Path, dst: Path) -> None:
	dst.parent.mkdir(parents=True, exist_ok=True)
	shutil.copy2(src, dst)
	print(f"{src} -> {dst}")


def install(mvad_root: str, mvrec_root: str) -> None:
	mvad_root = Path(mvad_root).resolve()
	mvrec_root = Path(mvrec_root).resolve()
	if not (mvad_root / "model" / "mvad.py").exists():
		raise FileNotFoundError(f"MVAD root does not look valid: {mvad_root}")
	copy_file(mvrec_root / "model" / "mvrec_plugin.py", mvad_root / "model" / "mvrec_plugin.py")
	copy_file(mvrec_root / "model" / "mvad_mvrec.py", mvad_root / "model" / "mvad_mvrec.py")
	copy_file(mvrec_root / "data_realiad_mv_split.py", mvad_root / "data" / "realiad_mv_split.py")
	for pattern in ("mvad_realiad_split*.py", "mvad_realiad_mvrec*.py"):
		for cfg in (mvrec_root / "configs" / "mvad").glob(pattern):
			copy_file(cfg, mvad_root / "configs" / "mvad" / cfg.name)
	print("MV-REC shim installed. Use model.name='mvad_mvrec' or the copied configs.")


def parse_args():
	parser = argparse.ArgumentParser(description="Install MV-REC shim files into an MVAD checkout.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--mvrec-root", default=r"F:\baseline\MVREC")
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	install(args.mvad_root, args.mvrec_root)
