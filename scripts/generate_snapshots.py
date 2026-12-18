"""Build reusable train and validation snapshots for pretrain_vgae.py."""
import argparse
from collections import Counter
import torch
from data.snapshot_dataset import add_snapshot_args, load_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="data/multi_topology/train")
    parser.add_argument("--val-dir", default="data/multi_topology/val")
    add_snapshot_args(parser)
    parser.set_defaults(snapshot_dir="data/vgae_snapshots")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for split, dataset in zip(("train", "val"), load_datasets(args)):
        print(split, Counter(s.topology for s in dataset))


if __name__ == "__main__":
    main()
