import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


RUNS = [
	("baseline", "baseline", "configs/mvad/mvad_realiad_split.py"),
	("plugin_skeleton", "control", "configs/mvad/mvad_realiad_mvrec_skeleton.py"),
	("query_veil", "target_query_calibration", "configs/mvad/mvad_realiad_mvrec_query_veil.py"),
	("load_only", "support_load_calibration", "configs/mvad/mvad_realiad_mvrec_load_only.py"),
	("refdev_only", "support_reference_calibration", "configs/mvad/mvad_realiad_mvrec_refdev_only.py"),
	("lrc", "joint_load_reference_calibration", "configs/mvad/mvad_realiad_mvrec_lrc.py"),
	("gate", "context_injection_calibration", "configs/mvad/mvad_realiad_mvrec_gate.py"),
	("full_mvrec", "full", "configs/mvad/mvad_realiad_mvrec.py"),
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
		mode="test",
		sleep=-1,
		memory=-1,
		dist_url="env://",
		logger_rank=0,
		opts=opts,
	)


def flatten_batch(batch: Dict[str, Any]):
	imgs = batch["img"]
	masks = batch["img_mask"]
	if len(imgs.shape) != 4:
		imgs = imgs.view(imgs.shape[0] * 5, *imgs.size()[2:])
		masks = masks.view(masks.shape[0] * 5, *masks.size()[2:])
	cls_names = []
	for i in range(len(batch["cls_name"][0])):
		for j in range(len(batch["cls_name"])):
			cls_names.append(batch["cls_name"][j][i])
	anomalies = []
	for i in range(len(batch["anomaly"][0])):
		for j in range(len(batch["anomaly"])):
			anomalies.append(int(batch["anomaly"][j][i]))
	sample_anomaly = batch.get("sample_anomaly", torch.tensor([0]))
	return imgs, masks, np.array(cls_names), np.array(anomalies), sample_anomaly


def sample_class_name(sample):
	items = sample if isinstance(sample, list) else [sample]
	return items[0].get("cls_name", "")


def sample_is_anomaly(sample):
	items = sample if isinstance(sample, list) else [sample]
	return any(item.get("anomaly", 0) == 1 for item in items)


def pick_indices(dataset, max_batches: int, balanced_anomaly: bool, classes: List[str]):
	if not balanced_anomaly:
		return list(range(min(max_batches, len(dataset))))
	target_classes = classes if classes else dataset.cls_names[:1]
	indices = []
	for cls_name in target_classes:
		normal_idx = None
		anomaly_idx = None
		for idx in range(len(dataset)):
			sample = dataset.data_all[idx]
			if sample_class_name(sample) != cls_name:
				continue
			is_anomaly = sample_is_anomaly(sample)
			if is_anomaly and anomaly_idx is None:
				anomaly_idx = idx
			if not is_anomaly and normal_idx is None:
				normal_idx = idx
			if normal_idx is not None and anomaly_idx is not None:
				break
		indices.extend([idx for idx in [normal_idx, anomaly_idx] if idx is not None])
	for idx in range(len(dataset)):
		if len(indices) >= max_batches:
			break
		if idx not in indices:
			indices.append(idx)
	return indices


def run_one(name, category, config, args):
	from configs import get_cfg
	from data import get_dataset
	from model import get_model
	from util.metric import get_evaluator

	print(f"loading cfg/dataset: {name}", flush=True)
	opts = [
		"trainer.data.num_workers_per_gpu=0",
		"trainer.data.persistent_workers=False",
		"trainer.data.batch_size=1",
		"trainer.data.batch_size_per_gpu_test=1",
		"fvcore_is=False",
		"use_adeval=False",
		"metrics=['mAUROC_sp_max','mAP_sp_max']",
	]
	if args.classes:
		opts.append(f"data.cls_names={args.classes!r}")
	opts.extend(args.opts)
	cfg = get_cfg(make_terminal(config, opts))
	cfg.evaluator.kwargs["metrics"] = cfg.metrics
	cfg.evaluator.kwargs["use_adeval"] = False
	_, test_set = get_dataset(cfg)
	print(f"dataset ready: {name}, test={len(test_set)}", flush=True)
	indices = pick_indices(test_set, args.test_batches, args.balanced_anomaly, args.classes)
	device = torch.device(args.device)
	print(f"building model: {name}", flush=True)
	net = get_model(cfg.model).to(device)
	net.eval()
	evaluator = get_evaluator(cfg.evaluator)
	print(f"model ready: {name}", flush=True)

	imgs_masks, anomaly_maps, cls_names, anomalys, sample_anomalys, sample_predicts = [], [], [], [], [], []
	losses = []
	t0 = time.time()
	with torch.no_grad():
		for step, dataset_idx in enumerate(indices):
			print(f"{name} batch {step + 1}/{len(indices)} idx={dataset_idx}", flush=True)
			batch = test_set[dataset_idx]
			batch = torch.utils.data.default_collate([batch])
			imgs, masks, cls_arr, anomaly_arr, sample_anomaly = flatten_batch(batch)
			imgs = imgs.to(device)
			feats_t, feats_s = net(imgs)
			loss = sum((a - b).pow(2).mean() for a, b in zip(feats_t, feats_s))
			losses.append(float(loss.cpu()))
			anomaly_map, _ = evaluator.cal_anomaly_map(
				feats_t,
				feats_s,
				[imgs.shape[2], imgs.shape[3]],
				uni_am=False,
				amap_mode="add",
				gaussian_sigma=4,
			)
			masks[masks > 0.5], masks[masks <= 0.5] = 1, 0
			imgs_masks.append(masks.cpu().numpy().astype(int))
			anomaly_maps.append(anomaly_map)
			cls_names.append(cls_arr)
			anomalys.append(anomaly_arr.astype(int))
			sample_predicts.append(anomaly_map.max(axis=(1, 2)))
			sample_anomalys.append(sample_anomaly.cpu().numpy().astype(int))

	results = {
		"imgs_masks": np.concatenate(imgs_masks, axis=0),
		"anomaly_maps": np.concatenate(anomaly_maps, axis=0),
		"cls_names": np.concatenate(cls_names, axis=0),
		"anomalys": np.concatenate(anomalys, axis=0),
		"smp_pre": np.concatenate(sample_predicts, axis=0),
		"smp_masks": np.concatenate(sample_anomalys, axis=0),
	}
	metric_rows = []
	for cls_name in sorted(set(results["cls_names"])):
		try:
			metrics = evaluator.run(results, cls_name, logger=None)
		except ValueError as exc:
			metrics = {"metric_error": str(exc)}
		row = {
			"name": name,
			"category": category,
			"config": config,
			"class": cls_name,
			"test_batches": len(indices),
			"num_images": int((results["cls_names"] == cls_name).sum()),
			"loss_mean": sum(losses) / max(len(losses), 1),
			"elapsed_sec": time.time() - t0,
		}
		row.update(metrics)
		metric_rows.append(row)
	return metric_rows


def main(args):
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	os.environ.setdefault("NUMBA_DISABLE_CACHE", "1")
	disable_numba_cache_for_smoke()
	add_mvad_to_path(args.mvad_root)
	os.chdir(args.mvad_root)
	if args.device == "cuda" and not torch.cuda.is_available():
		raise RuntimeError("CUDA requested but unavailable")
	selected = set(args.only) if args.only else None
	rows = []
	for name, category, config in RUNS:
		if selected is not None and name not in selected:
			continue
		print(f"==> {name}: {config}", flush=True)
		rows.extend(run_one(name, category, config, args))
	json_path = out_dir / "mvrec_limited_metrics.json"
	csv_path = out_dir / "mvrec_limited_metrics.csv"
	json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
	fieldnames = sorted({key for row in rows for key in row.keys()})
	with open(csv_path, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)
	print(f"saved: {json_path}")
	print(f"saved: {csv_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Run bounded MVAD evaluator metrics for MV-REC ablations.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation")
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--test-batches", type=int, default=20)
	parser.add_argument("--balanced-anomaly", action="store_true")
	parser.add_argument("--classes", nargs="*", default=["audiojack", "pcb", "zipper"])
	parser.add_argument("--only", nargs="*", default=[])
	parser.add_argument("opts", nargs="*", help="Additional config overrides.")
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
