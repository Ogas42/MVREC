import argparse
import json
from pathlib import Path


def group5(items):
	return [items[i : i + 5] for i in range(0, len(items), 5) if len(items[i : i + 5]) == 5]


def main(args):
	source = Path(args.source)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	with open(source, "r", encoding="utf-8") as f:
		data = json.load(f)

	train_groups = group5(data["train"])
	test_groups = group5(data["test"])
	normal_test = [g for g in test_groups if all(item["anomaly_class"] == "OK" for item in g)]
	abnormal_test = [g for g in test_groups if any(item["anomaly_class"] != "OK" for item in g)]

	subset = {
		"meta": data.get("meta", {}),
		"train": [item for group in train_groups[: args.train_groups] for item in group],
		"test": [item for group in normal_test[: args.normal_test_groups] for item in group]
		+ [item for group in abnormal_test[: args.abnormal_test_groups] for item in group],
	}

	out_path = output_dir / "mint.json"
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(subset, f, ensure_ascii=False, indent=2)

	summary = {
		"output": str(out_path),
		"train_images": len(subset["train"]),
		"train_groups": len(subset["train"]) // 5,
		"test_images": len(subset["test"]),
		"test_groups": len(subset["test"]) // 5,
		"normal_test_groups": args.normal_test_groups,
		"abnormal_test_groups": args.abnormal_test_groups,
	}
	print(json.dumps(summary, indent=2))


def parse_args():
	parser = argparse.ArgumentParser(description="Create a small mint-only Real-IAD JSON subset.")
	parser.add_argument("--source", default=r"F:\realiad\realiad_jsons\mint.json")
	parser.add_argument("--output-dir", default=r"F:\baseline\MVREC\ablation\mint_subset_jsons")
	parser.add_argument("--train-groups", type=int, default=20)
	parser.add_argument("--normal-test-groups", type=int, default=20)
	parser.add_argument("--abnormal-test-groups", type=int, default=20)
	return parser.parse_args()


if __name__ == "__main__":
	main(parse_args())
