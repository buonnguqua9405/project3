import unittest

import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from config import Config
from data.loader import get_node_features_from_graph
from data.snapshot_dataset import GraphDataset, distance_targets
from models import MNVGAE
from models.vgae_decoders import VGAEDecoders


class MultitaskTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.Graph()
        for i in range(4):
            self.graph.add_node(i, is_function_node=True, cpu_total=20, ram_total=10,
                                hdd_total=5, proc_delay=1, cost_cpu=2,
                                _ram_times=[0, 2], _ram_values=[10, 4])
        for u, v, d in [(0, 1, 1.), (1, 2, 1.), (0, 2, 5.), (2, 3, 1.)]:
            self.graph.add_edge(u, v, delay=d, bw_total=10,
                                _bw_times=[0.], _bw_values=[5. if v == 1 else 10.])

    def sample(self):
        pairs = torch.tensor(list(self.graph.edges())).T
        attrs = [self.graph[u][v] for u, v in self.graph.edges()]
        return Data(x=torch.from_numpy(get_node_features_from_graph(self.graph, 16, 2)),
                    edge_index=torch.cat([pairs, pairs.flip(0)], 1),
                    edge_delay=torch.tensor([a["delay"] for a in attrs]).repeat(2),
                    edge_util=torch.tensor([1 - a["_bw_values"][0]/10 for a in attrs]).repeat(2),
                    topology="toy")

    def test_features_and_hidden_links(self):
        sample = self.sample()
        torch.testing.assert_close(sample.x[0, :8], torch.tensor([1., .4, 1., 1., 1., 1., .75, .5]))
        masked = GraphDataset([sample], mask_fraction=.5)[0]
        self.graph.remove_edges_from(masked.pos_index.T.tolist())
        expected = get_node_features_from_graph(self.graph, 16, 2)
        torch.testing.assert_close(masked.x, torch.from_numpy(expected))

    def test_hops_and_delay_are_independent(self):
        pairs, target, _ = distance_targets(3, ((0, 1, 1.), (1, 2, 1.), (0, 2, 5.)))
        labels = dict(zip(map(tuple, pairs.T.tolist()), target.tolist()))
        self.assertEqual(labels[(0, 2)], [1., 2.])

    def test_both_losses_reach_encoder(self):
        cfg = Config()
        cfg.vgae.d_in = 16
        model = MNVGAE(cfg)
        heads = VGAEDecoders(32)
        batch = next(iter(DataLoader(GraphDataset([self.sample(), self.sample()]), batch_size=2)))
        u, v = batch.pair_index
        self.assertTrue((batch.batch[u] == batch.batch[v]).all())
        mu, _ = model.encode(batch.x, batch.edge_index)
        torch.testing.assert_close(heads.predict_distance(mu[u], mu[v]),
                                   heads.predict_distance(mu[v], mu[u]))
        aux = heads(model, batch, mu)
        self.assertEqual(aux.shape, (2, 5))
        for i in range(2):
            grad = torch.autograd.grad(aux[:, i].mean(), model.skip.weight, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
