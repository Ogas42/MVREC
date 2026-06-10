import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from einops import rearrange
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision import transforms


def add_mvad_to_path(mvad_root: str) -> None:
	mvad_root = os.path.abspath(mvad_root)
	if mvad_root not in sys.path:
		sys.path.insert(0, mvad_root)


def view_id_from_path(image_path: str) -> int:
	stem = Path(image_path).stem
	for part in stem.split("_"):
		if len(part) == 2 and part[0].upper() == "C" and part[1].isdigit():
			view = int(part[1]) - 1
			if 0 <= view < 5:
				return view
	raise ValueError(f"Cannot infer Real-IAD view id from path: {image_path}")


def sample_key_from_path(image_path: str) -> str:
	parts = Path(image_path).parts
	if "OK" in parts:
		idx = parts.index("OK")
		if idx + 1 < len(parts):
			return "/".join(parts[: idx + 2])
	stem = Path(image_path).stem
	tokens = stem.split("_")
	if len(tokens) >= 2:
		return "_".join(tokens[:2])
	return stem


def discover_classes(json_root: str, cls_names: Sequence[str]) -> List[str]:
	if cls_names:
		return list(cls_names)
	classes = [p.stem for p in Path(json_root).glob("*.json")]
	classes.sort()
	return classes


def load_normal_samples(json_root: str, image_root: str, cls_names: Sequence[str], max_samples: int = 0) -> List[List[str]]:
	samples = []
	for cls_name in discover_classes(json_root, cls_names):
		json_path = Path(json_root) / f"{cls_name}.json"
		if not json_path.exists():
			raise FileNotFoundError(f"Missing Real-IAD JSON: {json_path}")
		with open(json_path, "r", encoding="utf-8") as f:
			info = json.load(f)
		groups: Dict[str, Dict[int, str]] = defaultdict(dict)
		for item in info["train"]:
			if item.get("anomaly_class") != "OK":
				continue
			rel_path = item["image_path"]
			view_id = view_id_from_path(rel_path)
			key = f"{cls_name}/{sample_key_from_path(rel_path)}"
			full_path = Path(image_root) / cls_name / rel_path
			if not full_path.exists():
				raise FileNotFoundError(f"Missing Real-IAD image: {full_path}")
			groups[key][view_id] = str(full_path)
		for key in sorted(groups.keys()):
			views = groups[key]
			if all(i in views for i in range(5)):
				samples.append([views[i] for i in range(5)])
				if max_samples > 0 and len(samples) >= max_samples:
					return samples
	return samples


def make_transform(size: int):
	return transforms.Compose(
		[
			transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
			transforms.CenterCrop((size, size)),
			transforms.ToTensor(),
			transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
		]
	)


def load_batch(paths: Sequence[Sequence[str]], transform) -> torch.Tensor:
	imgs = []
	for sample in paths:
		for path in sample:
			img = Image.open(path).convert("RGB")
			imgs.append(transform(img))
	return torch.stack(imgs, dim=0)


def window_mean_descriptors(feature: torch.Tensor, n_win: int) -> torch.Tensor:
	# feature: [B*5, C, H, W] -> [B, 5, P, C]
	b5, c, h, w = feature.shape
	if b5 % 5 != 0:
		raise ValueError(f"Expected batch divisible by 5 views, got {b5}")
	b = b5 // 5
	feat = rearrange(feature, "(b v) c h w -> b v h w c", v=5)
	pad_r = (n_win - w % n_win) % n_win
	pad_b = (n_win - h % n_win) % n_win
	if pad_r > 0 or pad_b > 0:
		feat = F.pad(feat, (0, 0, 0, pad_r, 0, pad_b))
	_, _, h_pad, w_pad, _ = feat.shape
	patch = rearrange(feat, "b v (j ph) (i pw) c -> b v (j i) ph pw c", j=n_win, i=n_win)
	return patch.mean(dim=(3, 4))


@torch.no_grad()
def precompute(args):
	add_mvad_to_path(args.mvad_root)
	from argparse import Namespace
	from model import get_model

	teacher_checkpoint = args.teacher_checkpoint
	if teacher_checkpoint and not os.path.isabs(teacher_checkpoint):
		teacher_checkpoint = str(Path(args.mvad_root) / teacher_checkpoint)

	model_t = Namespace()
	model_t.name = "timm_resnet34"
	model_t.kwargs = dict(
		pretrained=args.pretrained,
		checkpoint_path=teacher_checkpoint,
		strict=False,
		features_only=True,
		out_indices=[1, 2, 3],
	)
	net_t = get_model(model_t)
	net_t.eval()
	device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
	net_t.to(device)

	samples = load_normal_samples(args.json_root, args.image_root, args.cls_names, max_samples=args.max_samples)
	if not samples:
		raise RuntimeError("No complete 5-view normal training samples found.")

	transform = make_transform(args.size)
	sums = {
		0: torch.zeros(5, 196, 64, dtype=torch.float64),
		1: torch.zeros(5, 81, 128, dtype=torch.float64),
		2: torch.zeros(5, 36, 256, dtype=torch.float64),
	}
	count = 0
	windows = {0: 14, 1: 9, 2: 6}
	for start in range(0, len(samples), args.batch_size):
		batch_samples = samples[start : start + args.batch_size]
		imgs = load_batch(batch_samples, transform).to(device)
		feats = net_t(imgs)
		for scale_id, feat in enumerate(feats):
			desc = window_mean_descriptors(feat.detach().cpu(), windows[scale_id]).double()
			sums[scale_id] += desc.sum(dim=0)
		count += len(batch_samples)
		print(f"\rprocessed {count}/{len(samples)} normal samples", end="")
	print()

	refs = {}
	for scale_id, total in sums.items():
		ref = (total / max(count, 1)).float()
		refs[scale_id] = F.normalize(ref, dim=-1)
	for scale_id, ref in refs.items():
		print(f"scale{scale_id}: {tuple(ref.shape)}")

	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(
		{
			"refs": refs,
			"meta": {
				"image_root": args.image_root,
				"json_root": args.json_root,
				"cls_names": list(args.cls_names),
				"num_samples": count,
				"size": args.size,
			},
		},
		out_path,
	)
	print(f"saved: {out_path}")


def parse_args():
	parser = argparse.ArgumentParser(description="Precompute MV-REC Real-IAD normal reference bank.")
	parser.add_argument("--mvad-root", default=r"F:\baseline\MVAD")
	parser.add_argument("--image-root", default=r"F:\realiad\realiad_256")
	parser.add_argument("--json-root", default=r"F:\realiad\realiad_jsons")
	parser.add_argument("--output", default=r"F:\baseline\MVREC\refs\realiad_mvrec_ref.pt")
	parser.add_argument("--teacher-checkpoint", default=r"model/pretrain/resnet34-43635321.pth")
	parser.add_argument("--pretrained", action="store_true")
	parser.add_argument("--device", default="cuda")
	parser.add_argument("--size", type=int, default=256)
	parser.add_argument("--batch-size", type=int, default=8)
	parser.add_argument("--max-samples", type=int, default=0)
	parser.add_argument("--cls-names", nargs="*", default=[])
	return parser.parse_args()


if __name__ == "__main__":
	precompute(parse_args())
