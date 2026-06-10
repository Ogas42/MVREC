import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List

import torch


RUNS = {
	"full_mvrec": "configs/mvad/mvad_realiad_mvrec.py",
	"plugin_skeleton": "configs/mvad/mvad_realiad_mvrec_skeleton.py",
	"query_veil": "configs/mvad/mvad_realiad_mvrec_query_veil.py",
	"lrc": "configs/mvad/mvad_realiad_mvrec_lrc.py",
	"gate": "configs/mvad/mvad_realiad_mvrec_gate.py",
	"stable_mvrec": "configs/mvad/mvad_realiad_mvrec_stable.py",
}


def add_mvad_to_path(mvad_root: str) -> None:
	mvad_root = os.path.abspath(mvad_root)
	if mvad_root not in sys.path:
		sys.path.insert(0, mvad_root)


def make_terminal(cfg_path: str, opts: List[str]) -> Namespace:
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


def tensor_stats(x: torch.Tensor) -> Dict[str, float]:
	x = x.detach().float().flatten().cpu()
	if x.numel() == 0:
		return {"mean": 0.0, "std": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
	qs = torch.quantile(x, torch.tensor([0.5, 0.9, 0.99]))
	return {
		"mean": float(x.mean()),
		"std": float(x.std(unbiased=False)),
		"min": float(x.min()),
		"p50": float(qs[0]),
		"p90": float(qs[1]),
		"p99": float(qs[2]),
		"max": float(x.max()),
	}


def diag_stats(diag: Dict[str, torch.Tensor]) -> Dict[str, Any]:
	out: Dict[str, Any] = {}
	for key in [
		"target_dev",
		"adaptive_mask",
		"query_mask",
		"support_dev",
		"load",
		"overuse",
		"weighted_support_dev",
		"weighted_overuse",
		"gate",
	]:
		value = diag.get(key)
		if torch.is_tensor(value):
			out[key] = tensor_stats(value)
	score_raw = diag.get("score_raw")
	score_calibrated = diag.get("score_calibrated")
	if torch.is_tensor(score_raw) and torch.is_tensor(score_calibrated):
		delta = score_raw - score_calibrated
		out["score_penalty"] = tensor_stats(delta)
		raw_topk = torch.topk(score_raw, k=min(4, score_raw.size(-1)), dim=-1).indices
		cal_topk = diag.get("topk_index")
		if torch.is_tensor(cal_topk) and cal_topk.shape == raw_topk.shape:
			out["topk_changed_fraction"] = float((raw_topk != cal_topk).any(dim=-1).float().mean().cpu())
	return out


def run_one(args, name: str, config: str) -> Dict[str, Any]:
	from configs import get_cfg
	from data import get_dataset
	from model import get_model

	opts = [
		"trainer.data.num_workers_per_gpu=0",
		"trainer.data.persistent_workers=False",
		"trainer.data.batch_size=1",
		"trainer.data.batch_size_per_gpu_test=1",
		"fvcore_is=False",
		"model.kwargs.mvrec.collect_diagnostics=True",
	]
	if args.cls_name:
		opts.append(f"data.cls_names=['{args.cls_name}']")
	if args.json_root:
		opts.append(f"data.json_root={args.json_root.replace(os.sep, '/')}")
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
	batch = next(iter(loader))
	imgs = flatten_imgs(batch).to(args.device)

	net = get_model(cfg.model).to(args.device)
	if hasattr(net, "set_collect_diagnostics"):
		net.set_collect_diagnostics(True)
	net.train()
	with torch.no_grad():
		feats_t, feats_s = net(imgs)
	loss = sum((a - b).pow(2).mean() for a, b in zip(feats_t, feats_s))

	blocks = getattr(getattr(net, "mff_oce", None), "last_mvrec_diag", {})
	return {
		"name": name,
		"config": config,
		"class": args.cls_name,
		"json_root": args.json_root,
		"loss": float(loss.detach().cpu()),
		"num_diag_blocks": len(blocks),
		"blocks": {block_name: diag_stats(diag) for block_name, diag in blocks.items()},
	}


def main(args):
	add_mvad_to_path(args.mvad_root)
	out = Path(args.output).resolve()
	os.chdir(args.mvad_root)
	if args.device == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
	selected = args.only or ["full_mvrec", "plugin_skeleton", "query_veil", "lrc", "gate"]
	rows = []
	for name in selected:
		if name not in RUNS:
			raise SystemExit(f"Unknown run: {name}")
		print(f"==> diagnose {name}")
		rows.append(run_one(args, name, RUNS[name]))
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
	print(json.dumps(rows, indent=2))
	print(f"saved: {out}")


def parse_args():
	parser = argparse.ArgumentParser(description="Diagnose MV-REC calibration strength on a real Real-IAD batch.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\ablation\mvrec_real_batch_diagnostics.json")
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--cls-name", default="mint")
	parser.add_argument("--json-root", default=r"F:/baseline/MVREC/ablation/mint_subset_jsons")
	parser.add_argument("--only", nargs="*", default=[])
	parser.add_argument("opts", nargs="*")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
