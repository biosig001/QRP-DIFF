import argparse
from pathlib import Path

import numpy as np


def parse_subject_and_index(path: Path):
    stem = path.stem
    prefix, index = stem.rsplit("_", 1)
    return prefix, int(index)


def split_one_dataset(dataset: str, data_root: Path, train_ratio: float = 0.8):
    dataset_dir = data_root / "Formatting" / dataset
    paths = sorted(dataset_dir.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"No formatted segments found in {dataset_dir}")

    grouped = {}
    for path in paths:
        prefix, index = parse_subject_and_index(path)
        grouped.setdefault(prefix, []).append((index, str(path)))

    train_paths = []
    val_paths = []
    for prefix, items in sorted(grouped.items()):
        items = sorted(items, key=lambda item: item[0])
        split_idx = int(len(items) * float(train_ratio))
        split_idx = min(max(split_idx, 1), len(items) - 1)
        train_paths.extend(path for _, path in items[:split_idx])
        val_paths.extend(path for _, path in items[split_idx:])

    partition = {
        "dataset": dataset,
        "trainset": train_paths,
        "valset": val_paths,
    }
    save_dir = data_root / "partition"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{dataset}_Partition_same_record.npy"
    np.save(save_path, partition)

    print(f"[{dataset}] train={len(train_paths)} val={len(val_paths)}")
    print(f"[{dataset}] saved {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Create chronological 80/20 train/val splits for QRP-DIFF.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", "BIDMC", "CapnoBase", "WESAD"],
    )
    parser.add_argument("--data-root", required=True, help="Root that contains Formatting/<dataset>/*.npy")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    datasets = ["BIDMC", "CapnoBase", "WESAD"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        split_one_dataset(dataset=dataset, data_root=data_root, train_ratio=args.train_ratio)


if __name__ == "__main__":
    main()
