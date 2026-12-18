"""Read-only adjacency diagnostic on training graphs and a synthetic graph."""
import argparse
import random

import networkx as nx
import numpy as np
import torch

from config import Config
from data import get_node_features_from_graph, parse_episode
from models import MNVGAE


GRAPHS = {
    "CONUS": "data/conus_high_load/train/episode_0000.json",
    "Cogent": "data/experiment_02/train/episode_0000.json",
    "Synthetic50": "data/topologies/topo_50.json",
}


@torch.no_grad()
def scores(model, graph):
    # Recompute degree and bandwidth features after removing edges.
    x = torch.from_numpy(get_node_features_from_graph(graph, model.skip.in_features, 0))
    edges = list(graph.edges())
    edge_index = torch.tensor(edges + [(v, u) for u, v in edges]).T.contiguous()
    z = model(x, edge_index)[0].numpy()
    return z @ z.T


def auc(matrix, positives, negatives):
    pos = matrix[tuple(np.asarray(positives).T)][:, None]
    neg = matrix[tuple(np.asarray(negatives).T)]
    return ((pos > neg) + 0.5 * (pos == neg)).mean()


def hide_edges(graph, count, seed):
    masked = graph.copy()
    hidden = []
    for u, v in random.Random(seed).sample(list(graph.edges()), graph.number_of_edges()):
        masked.remove_edge(u, v)
        if nx.is_connected(masked):
            hidden.append((u, v))
        else:
            masked.add_edge(u, v, **graph[u][v])
        if len(hidden) == count:
            return masked, hidden
    raise ValueError("Insufficient removable edges to keep the graph connected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/experiment_11_scratch_wait/policy_epoch_01.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config()
    cfg.restore_future_config(checkpoint.get("arch_cfg") or checkpoint.get("pretrain_cfg") or {})
    model = MNVGAE(cfg).eval()
    model.load_state_dict(checkpoint["vgae"])
    for name, path in GRAPHS.items():
        graph, *_ = parse_episode(path)
        negatives = list(nx.non_edges(graph))
        full = auc(scores(model, graph), list(graph.edges()), negatives)
        count = max(1, round(0.05 * graph.number_of_edges()))
        masked_aucs = []
        for seed in range(30):
            masked, hidden = hide_edges(graph, count, seed)
            masked_aucs.append(auc(scores(model, masked), hidden, negatives))
        print(f"{name}: full AUC={full:.4f}, hidden={count}, "
              f"masked AUC={np.mean(masked_aucs):.4f}, SD={np.std(masked_aucs):.4f}")


if __name__ == "__main__":
    main()
