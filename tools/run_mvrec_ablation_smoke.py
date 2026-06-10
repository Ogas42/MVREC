import argparse
import csv
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch


RUNS = [
	("baseline", "configs/mvad/mvad_realiad_split.py", "baseline"),
	("plugin_skeleton", "configs/mvad/mvad_realiad_mvrec_skeleton.py", "control"),
	("query_veil", "configs/mvad/mvad_realiad_mvrec_query_veil.py", "target_query_calibration"),
	("load_only", "configs/mvad/mvad_realiad_mvrec_load_only.py", "support_load_calibration"),
	("refdev_only", "configs/mvad/mvad_realiad_mvrec_refdev_only.py", "support_reference_calibration"),
	("lrc", "configs/mvad/mvad_realiad_mvrec_lrc.py", "joint_load_reference_calibration"),
	("gate", "configs/mvad/mvad_realiad_mvrec_gate.py", "context_injection_calibration"),
	("full_mvrec", "configs/mvad/mvad_realiad_mvrec.py", "full"),
]


def add_mvad_to_path(mvad_root: str) -> None:
	mvad_root = os.path.abspath(mvad_root)
	if mvad_root not in sys.path:
		sys.path.insert(0, mvad_root)


def disable_numba_cache_for_smoke() -> None:
	try:
		import numba
	except Exception:
		return
	orig_njit = numba.njit

	def njit_no_cache(*args, **kwargs):
		kwargs["cache"] = False
		return orig_njit(*args, **kwargs)

	numba.njit = njit_no_cache


def make_terminal(cfg_path: str, opts: List[str]):
	from argparse import Namespace

	return Namespace(
		cfg_path=cfg_path,
		mode="train",
		sleep=-1,
		memory=-1,
		dist_url="env://",
		logger_rank=0,
		opts=opts,
	)


def flatten_imgs(batch: Dict[str, Any]) -> torch.Tensor:
	imgs = batch["img"]
	if len(imgs.shape) != 4:
		imgs = imgs.view(imgs.shape[0] * 5, *imgs.size()[2:])
	return imgs


def safe_mean(tensor: torch.Tensor) -> float:
	return float(tensor.detach().float().mean().cpu())


def collect_diag(net) -> Dict[str, float]:
	module = getattr(net, "mff_oce", None)
	if module is None:
		return {}
	blocks = getattr(module, "last_mvrec_diag", {})
	if not blocks:
		return {}
	out: Dict[str, float] = {}
	keys = ["query_mask", "target_dev", "support_dev", "load", "overuse", "gate"]
	for key in keys:
		values = []
		for diag in blocks.values():
			value = diag.get(key)
			if torch.is_tensor(value):
				values.append(value.float().mean())
		if values:
			out[f"diag_{key}_mean"] = float(torch.stack(values).mean().cpu())
	return out


def run_one(name: str, config: str, category: str, args) -> Dict[str, Any]:
	from configs import get_cfg
	from data import get_dataset
	from model import get_model

	opts = [
		"trainer.data.num_workers_per_gpu=0",
		"trainer.data.persistent_workers=False",
		"trainer.data.batch_size=1",
		"trainer.data.batch_size_per_gpu_test=1",
		"fvcore_is=False",
	]
	if name != "baseline":
		opts.append("model.kwargs.mvrec.collect_diagnostics=True")
	opts.extend(args.opts)

	cfg = get_cfg(make_terminal(config, opts))
	cfg.dist = False
	cfg.world_size = 1
	cfg.rank = 0
	cfg.local_rank = 0
	cfg.master = True
	if cfg.trainer.data.batch_size:
		cfg.trainer.data.batch_size_per_gpu = cfg.trainer.data.batch_size

	train_set, _ = get_dataset(cfg)
	loader = torch.utils.data.DataLoader(train_set, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
	device = torch.device(args.device)
	net = get_model(cfg.model).to(device)
	if hasattr(net, "set_collect_diagnostics"):
		net.set_collect_diagnostics(True)
	net.train()
	optim = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr)

	losses = []
	classes = []
	t0 = time.time()
	for step, batch in enumerate(loader):
		if step >= args.train_batches:
			break
		imgs = flatten_imgs(batch).to(device)
		optim.zero_grad(set_to_none=True)
		feats_t, feats_s = net(imgs)
		loss = sum((a - b).pow(2).mean() for a, b in zip(feats_t, feats_s))
		loss.backward()
		optim.step()
		losses.append(float(loss.detach().cpu()))
		cls_name = batch["cls_name"][0][0] if isinstance(batch["cls_name"], list) else str(batch["cls_name"])
		classes.append(cls_name)

	elapsed = time.time() - t0
	rec: Dict[str, Any] = {
		"name": name,
		"category": category,
		"config": config,
		"train_batches": len(losses),
		"loss_mean": sum(losses) / max(len(losses), 1),
		"loss_last": losses[-1] if losses else "",
		"classes_seen": ";".join(sorted(set(classes))),
		"elapsed_sec": elapsed,
	}
	rec.update(collect_diag(net))
	return rec


def main(args):
	output_dir = Path(args.output_dir)
	if not output_dir.is_absolute():
		output_dir = Path.cwd() / output_dir
	args.output_dir = str(output_dir)
	os.environ.setdefault("NUMBA_DISABLE_CACHE", "1")
	disable_numba_cache_for_smoke()
	add_mvad_to_path(args.mvad_root)
	os.chdir(args.mvad_root)
	if args.device == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
	selected = set(args.only) if args.only else None
	rows = []
	for name, config, category in RUNS:
		if selected is not None and name not in selected:
			continue
		print(f"==> {name}: {config}")
		row = run_one(name, config, category, args)
		rows.append(row)
		print(json.dumps(row, ensure_ascii=False, indent=2))

	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	json_path = out_dir / "mvrec_ablation_smoke.json"
	csv_path = out_dir / "mvrec_ablation_smoke.csv"
	json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
	fieldnames = sorted({key for row in rows for key in row.keys()})
	with open(csv_path, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)
	print(f"saved: {json_path}")
	print(f"saved: {csv_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Run quick executable MV-REC categorized ablation smoke checks.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output-dir", default="ablation")
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--train-batches", type=int, default=1)
	parser.add_argument("--lr", type=float, default=1e-5)
	parser.add_argument("--only", nargs="*", default=[])
	parser.add_argument("opts", nargs="*", help="Additional config overrides for every run.")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
