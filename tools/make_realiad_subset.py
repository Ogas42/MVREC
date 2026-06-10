import argparse
import json
from pathlib import Path


def group5(items):
	return [items[i : i + 5] for i in range(0, len(items), 5) if len(items[i : i + 5]) == 5]


def build_subset(source: Path, train_groups: int, normal_test_groups: int, abnormal_test_groups: int):
	with source.open("r", encoding="utf-8") as f:
		data = json.load(f)
	train = group5(data["train"])
	test = group5(data["test"])
	normal = [g for g in test if all(item["anomaly_class"] == "OK" for item in g)]
	abnormal = [g for g in test if any(item["anomaly_class"] != "OK" for item in g)]
	return {
		"meta": data.get("meta", {}),
		"train": [item for group in train[:train_groups] for item in group],
		"test": [item for group in normal[:normal_test_groups] for item in group]
		+ [item for group in abnormal[:abnormal_test_groups] for item in group],
	}


def main(args):
	source_root = Path(args.source_root)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	classes = args.classes
	summary = {}
	for cls_name in classes:
		source = source_root / f"{cls_name}.json"
		if not source.exists():
			raise FileNotFoundError(source)
		subset = build_subset(source, args.train_groups, args.normal_test_groups, args.abnormal_test_groups)
		out = output_dir / f"{cls_name}.json"
		with out.open("w", encoding="utf-8") as f:
			json.dump(subset, f, ensure_ascii=False, indent=2)
		summary[cls_name] = {
			"output": str(out),
			"train_groups": len(subset["train"]) // 5,
			"test_groups": len(subset["test"]) // 5,
			"train_images": len(subset["train"]),
			"test_images": len(subset["test"]),
		}
	print(json.dumps(summary, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Create Real-IAD multi-class 5-view JSON subsets.")
	parser.add_argument("--source-root", default=r"F:\realiad\realiad_jsons")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation\multi5_subset_jsons")
	parser.add_argument("--classes", nargs="+", default=["audiojack", "bottle_cap", "mint", "pcb", "usb"])
	parser.add_argument("--train-groups", type=int, default=20)
	parser.add_argument("--normal-test-groups", type=int, default=10)
	parser.add_argument("--abnormal-test-groups", type=int, default=10)
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
