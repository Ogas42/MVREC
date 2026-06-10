import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from data import DATA
from util.data import get_img_loader


@DATA.register_module
class RealIAD_MV_Split(data.Dataset):
	"""Real-IAD multi-view dataset for separated image/json roots.

	Keeps the same output fields and 5-view sample layout as MVAD's RealIAD_MV.
	"""

	def __init__(self, cfg, train=True, transform=None, target_transform=None):
		self.image_root = getattr(cfg.data, "image_root", cfg.data.root)
		self.json_root = getattr(cfg.data, "json_root", cfg.data.root)
		self.train = train
		self.transform = transform
		self.target_transform = target_transform
		self.loader = get_img_loader(cfg.data.loader_type)
		self.loader_target = get_img_loader(cfg.data.loader_type_target)
		self.use_sample = cfg.data.use_sample
		self.views = cfg.data.views
		self.cls_names = cfg.data.cls_names
		if not isinstance(self.cls_names, list):
			self.cls_names = [self.cls_names]
		if len(self.cls_names) == 0:
			self.cls_names = sorted([p.stem for p in Path(self.json_root).glob("*.json")])

		meta_info = {}
		for cls_name in self.cls_names:
			json_path = Path(self.json_root) / f"{cls_name}.json"
			if not json_path.exists():
				raise FileNotFoundError(f"Missing Real-IAD JSON: {json_path}")
			with open(json_path, "r", encoding="utf-8") as f:
				cls_info = json.load(f)
			data_cls_all = []
			for item in cls_info["train" if self.train else "test"]:
				anomaly = 0 if item["anomaly_class"] == "OK" else 1
				if len(self.views) > 0 and item["image_path"].split("_")[-2] not in self.views:
					continue
				data_cls_all.append(
					dict(
						img_path=f"{cls_name}/{item['image_path']}",
						mask_path="" if anomaly == 0 else f"{cls_name}/{item['mask_path']}",
						cls_name=cls_name,
						specie_name="" if anomaly == 0 else item["anomaly_class"],
						anomaly=anomaly,
					)
				)
			meta_info[cls_name] = data_cls_all

		self.data_all = []
		for cls_name in self.cls_names:
			data_cls_all = meta_info[cls_name]
			if self.use_sample:
				self.data_all.extend([data_cls_all[i : i + 5] for i in range(0, len(data_cls_all), 5) if len(data_cls_all[i : i + 5]) == 5])
			else:
				self.data_all.extend(data_cls_all)
		if self.train:
			random.shuffle(self.data_all)
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def _load_one(self, item):
		img_path = str(Path(self.image_root) / item["img_path"])
		img = self.loader(img_path)
		if item["anomaly"] == 0:
			img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode="L")
		else:
			mask_path = str(Path(self.image_root) / item["mask_path"])
			img_mask = np.array(self.loader_target(mask_path)) > 0
			img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode="L")
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		return img, img_mask, img_path

	def __getitem__(self, index):
		if self.use_sample:
			sample = self.data_all[index]
			imgs, masks, paths, cls_names, specie_names, anomalies = [], [], [], [], [], []
			for item in sample:
				img, img_mask, img_path = self._load_one(item)
				imgs.append(img.unsqueeze(0))
				masks.append(img_mask.unsqueeze(0))
				paths.append(img_path)
				cls_names.append(item["cls_name"])
				specie_names.append(item["specie_name"])
				anomalies.append(item["anomaly"])
			return {
				"img": torch.cat(imgs, dim=0),
				"img_mask": torch.cat(masks, dim=0),
				"cls_name": cls_names,
				"anomaly": anomalies,
				"img_path": paths,
				"sample_anomaly": 0 if 1 not in anomalies else 1,
			}

		item = self.data_all[index]
		img, img_mask, img_path = self._load_one(item)
		return {
			"img": img,
			"img_mask": img_mask,
			"cls_name": item["cls_name"],
			"anomaly": item["anomaly"],
			"img_path": img_path,
		}

