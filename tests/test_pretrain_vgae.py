import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import pretrain_vgae as pt
import train
from data.snapshot_dataset import GraphDataset, episode_snapshots, load_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from utils.vgae_loss import graph_losses, non_edges, recon_loss_sampled


def path_graph(n):
    u = torch.arange(n - 1)
    edges = torch.stack((u, u + 1))
    return Data(x=torch.ones(n, 8), edge_index=torch.cat((edges, edges.flip(0)), 1),
                edge_util=torch.full((2 * (n - 1),), .25), topology=str(n))


class PretrainTests(unittest.TestCase):
    def test_batch_isolated_edges_and_pooling(self):
        samples = [path_graph(4), path_graph(8)]
        loader = DataLoader(GraphDataset(samples, neg_ratio=10), batch_size=2)
        batch = next(iter(loader))
        u, v = batch.neg_index
        self.assertTrue((u < v).all())
        self.assertTrue((batch.batch[u] == batch.batch[v]).all())
        self.assertFalse(set(zip(u.tolist(), v.tolist())) & set(map(tuple, batch.edge_index.T.tolist())))
        model = pt.MNVGAE(pt.Config()).eval()
        z, pooled, mu, logvar = model(batch.x, batch.edge_index, batch=batch.batch)
        self.assertEqual(pooled.shape, (2, 64))
        recon, kl, _, _ = graph_losses(z, mu, logvar, batch)
        for i, graph in enumerate(samples):
            zi, gi, mi, li = model(graph.x, graph.edge_index)
            torch.testing.assert_close(gi, pooled[i])
            torch.testing.assert_close(kl[i], model.kl_loss(mi, li))
            expected = recon_loss_sampled(zi, graph.edge_index, graph.num_nodes, 10, zi.device)
            torch.testing.assert_close(recon[i], expected)

    def test_validation_hides_both_directions_and_recomputes_features(self):
        graph = path_graph(8)
        ds = GraphDataset([graph], mask_fraction=.4)
        item = ds[0]
        original = set(map(tuple, graph.edge_index.T.tolist()))
        hidden = set(map(tuple, item.pos_index.T.tolist()))
        visible = set(map(tuple, item.edge_index.T.tolist()))
        self.assertEqual(original - visible, hidden | {(v, u) for u, v in hidden})
        self.assertFalse(original & set(map(tuple, item.neg_index.T.tolist())))
        degree = torch.bincount(item.edge_index[0], minlength=8)
        torch.testing.assert_close(item.x[:, 5], degree / 7)
        torch.testing.assert_close(item.x[:, 4], .25 * (degree > 0))
        self.assertTrue(torch.equal(item.pos_index, ds[0].pos_index))
        self.assertTrue((graph.x == 1).all())

    def test_complete_and_empty_graph(self):
        z = torch.randn(3, 4, requires_grad=True)
        edges = torch.tensor([[0, 1, 0], [1, 2, 2]])
        self.assertEqual(non_edges(edges, 3).size(1), 0)
        for pairs in (edges, edges[:, :0]):
            loss = recon_loss_sampled(z, pairs, 3, 1, z.device)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_rank_ties(self):
        self.assertEqual(pt.ranking_metrics(np.ones(2), np.ones(2)), (.5, .5))
        self.assertEqual(pt.ranking_metrics(np.ones(2), np.zeros(2)), (1., 1.))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.val = self.root / "val"
        self.val.mkdir()
        self.path = self.root / "episode_0000.json"
        self.raw = {
            "V": {"0": {}, "1": {"server": True, "c_v": 10}, "2": {}},
            "E": [{"u": u, "v": u + 1, "b_l": 20, "d_l": 1} for u in (0, 1)],
            "F": [{"c_f": 5, "d_f": {"1": 5}}],
            "R": [{"T": t, "st_r": 0, "d_r": 2, "F_r": [0], "b_r": 1, "d_max": 10}
                  for t in (0, 10)],
        }
        self.path.write_text(json.dumps(self.raw))
        self.raw["R"][1]["T"] = 9
        (self.val / self.path.name).write_text(json.dumps(self.raw))

    def test_snapshot_history_and_cache(self):
        for policy in ("greedy", "random"):
            samples = episode_snapshots(self.path, interval=2, policy=policy)
            self.assertEqual([s["slot"] for s in samples], [0, 2, 4, 6, 8, 10])
            self.assertEqual([s["x"][1, 0].item() for s in samples], [0, .5, .5, 0, 0, .5])
            self.assertGreater(samples[1]["x"][0, 4], 0)
        args = ([self.path], "train", 2, ["greedy"], 42, self.root)
        load_split(*args)
        with patch("data.snapshot_dataset.episode_snapshots", side_effect=AssertionError):
            self.assertEqual(len(load_split(*args)), 6)
        self.path.write_text(json.dumps(self.raw))
        self.assertEqual(len(load_split(*args)), 5)

    def test_early_stopping_and_hrl_checkpoint(self):
        out = self.root / "best.pt"
        argv = ["pretrain_vgae.py", "--train-dir", str(self.root), "--val-dir", str(self.val),
                "--epochs", "5", "--patience", "1", "--min-delta", "100",
                "--out", str(out), "--device", "cpu"]
        with patch.object(sys, "argv", argv):
            pt.main()
        ckpt = torch.load(out, weights_only=True)
        lines = out.with_suffix(".csv").read_text().splitlines()
        val = [float(row.split(",")[3]) for row in lines if ",val,macro," in row]
        self.assertEqual(len(val), 2)
        self.assertEqual(ckpt["best_loss"], min(val))
        cfg = pt.Config()
        model = pt.MNVGAE(cfg)
        train.load_pretrained_vgae(model, str(out), torch.device("cpu"), cfg)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
