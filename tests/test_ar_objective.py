import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import torch

import evaluate
import train
from agents.ar import ar_targets
from utils import SFCRequest, VNF


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = train.Config(future_wait=True, candidate_ratios=True)
        self.cfg.vgae.d_in = 16
        self.cfg.qnet.batch_size = 2
        self.cfg.train.train_interval_sfc = 100
        self.cpu = torch.device("cpu")
        self.env = train.NFVEnvironment(self.cfg)
        self.graph = nx.Graph()
        self.graph.add_node(0, is_function_node=True, cpu_total=10, ram_total=10,
                            hdd_total=10, proc_delay=1)
        self.graph.add_node(1, is_function_node=False, cpu_total=0, ram_total=0,
                            hdd_total=0, proc_delay=0)
        self.graph.add_edge(0, 1, bw_total=10, delay=1)
        self.hl = train.HLAgent(self.cfg, self.cpu)
        self.ll = train.LLAgent(self.cfg, self.cpu)
        self.hl.epsilon = self.ll.epsilon = 0

    @staticmethod
    def request(index, demands=(10,)):
        return SFCRequest(index, 0, 1, 1, [VNF(i, n) for i, n in enumerate(demands)], 10, 0)

    def episode(self, requests):
        self.env.reset(self.graph, requests)
        with patch("train.total_deploy_cost", side_effect=AssertionError), \
                patch("train.compute_path_cost_delay", side_effect=AssertionError), \
                patch.object(self.env, "_node_placement_cost", side_effect=AssertionError), \
                patch.object(self.env, "estimate_sfc_max_cost", side_effect=AssertionError):
            return train.run_episode(self.env, train.MNVGAE(self.cfg), self.hl, self.ll,
                                     None, None, self.cfg, self.cpu)

    def test_scalar_networks(self):
        self.assertTrue(self.cfg.ar_only)
        self.assertEqual((self.cfg.d_hl_input, self.cfg.d_ll_input), (167, 253))
        self.assertEqual(self.hl.q_net.wait_head[0].in_features, 169)
        g, s = torch.zeros(3, 80), torch.zeros(3, 87)
        z = torch.zeros(3, 40)
        self.assertEqual(self.hl.q_net(g, s).shape, (3, 1))
        self.assertEqual(self.ll.q_net(g, z, z, torch.zeros(3, 6), s).shape, (3, 1))
        self.assertEqual(self.hl.q_net.wait_head(torch.zeros(3, 169)).shape, (3, 1))

    def test_retry_no_extra_credit(self):
        self.cfg.reward.wait_penalty = 1000
        stats = self.episode([self.request(i) for i in range(3)])
        self.assertEqual((stats["wait_count"], stats["wait_success"]), (2, 1))
        self.assertEqual((stats["accepted"], stats["rejected"]), (2, 1))
        self.assertEqual(stats["hl_reward"], 2)
        self.assertEqual(stats["ll_reward"], 2)
        self.assertFalse({"w_cost", "w_accept", "total_deploy_cost", "pareto_archive_size"} & stats.keys())
        self.assertEqual([r[2] for r in self.hl.buffer.buf], [1, 0, 0, 1, 0])
        self.assertEqual(sorted(x[1] for x in self.hl.wait_buffer), [0, 1])
        self.assertTrue(self.hl.buffer.buf[-1][-1])
        self.assertEqual(len(self.hl.buffer.buf[0][0]), 2)
        self.assertTrue(torch.isfinite(torch.tensor(self.hl.train_step())))

    def test_only_terminal_placement_gets_credit(self):
        stats = self.episode([self.request(0, (2, 3))])
        self.assertEqual((stats["accepted"], stats["ll_reward"]), (1, 1))
        first, last = self.ll.buffer.buf
        self.assertEqual(len(first[0]), 5)
        self.assertEqual(len(first[1]), 6)
        self.assertEqual((first[2], first[3], last[2], last[3]), (0, 0, 1, 1))
        self.assertTrue(torch.isfinite(torch.tensor(self.ll.train_step())))

    def test_rollback_has_zero_return(self):
        stats = self.episode([self.request(0, (2, 100))])
        self.assertEqual((stats["rejected"], stats["hl_reward"], stats["ll_reward"]), (1, 0, 0))
        self.assertFalse(self.env._pending)
        self.assertEqual(self.ll.buffer.buf[0][1:], (None, 0, 1))

    def test_undiscounted_double_dqn_and_terminal_mask(self):
        agent = SimpleNamespace(device=self.cpu, q_net=lambda x: x[:, :1],
                                target_net=lambda x: x[:, 1:])
        rows = (torch.tensor([[2., 3.], [1., 8.]]),)
        batch = [(None, rows, 1., False), (None, rows, 0., True), (None, None, 1., True)]
        values = ar_targets(agent, batch, lambda x: x, placement=False)
        torch.testing.assert_close(values, torch.tensor([4., 0., 1.]))

    def test_preferences_rejected(self):
        with self.assertRaisesRegex(ValueError, "Pareto"):
            train.run_episode(self.env, None, self.hl, self.ll, None, None,
                              self.cfg, self.cpu, fixed_weight=(1., 0.))

class AcceptanceCheckpointTests(unittest.TestCase):
    def test_train_resume_and_evaluate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "episodes"
            data.mkdir()
            episode = data / "episode_0000.json"
            episode.write_text(json.dumps({
                "V": {"0": {}, "1": {"server": True, "c_v": 20}, "2": {}},
                "E": [{"u": u, "v": u + 1, "b_l": 20, "d_l": 1} for u in (0, 1)],
                "F": [{"c_f": 2, "d_f": {"1": 1}}],
                "R": [{"T": 0, "st_r": 0, "d_r": 2, "F_r": [0], "b_r": 1, "d_max": 10}],
            }))
            last, best = root / "last.pt", root / "best.pt"
            argv = ["train.py", "--device", "cpu", "--train-file", str(episode),
                    "--val-file", str(episode), "--warmup-epochs", "0",
                    "--checkpoint", str(last), "--best-checkpoint", str(best),
                    "--log-dir", tmp, "--save-replay-buffer", "--future-wait"]
            for epoch in (1, 2):
                log = root / f"log{epoch}.csv"
                opts = ["--resume-train"] if epoch == 2 else []
                with patch.object(sys, "argv", argv + ["--epochs", str(epoch), "--csv", str(log)] + opts), \
                        patch("train.ParetoScalarizer", side_effect=AssertionError), \
                        patch("train.ParetoArchive", side_effect=AssertionError):
                    train.main()
                saved = torch.load(last, map_location="cpu", weights_only=True)
                self.assertEqual(saved["arch_cfg"]["objective"], "ar")
                self.assertEqual(saved["best_val_ar"], 1)
                self.assertFalse({"w_accept", "w_cost", "best_val_cost"} & saved.keys())
                self.assertEqual(len(saved["hl_buffer"]), epoch)
                with log.open() as handle:
                    self.assertFalse({"w_accept", "w_cost", "total_deploy_cost"} &
                                     set(csv.DictReader(handle).fieldnames))
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 1)
            for i in range(1, 12):
                (data / f"episode_{i:04d}.json").write_bytes(episode.read_bytes())
            out = root / "ar.json"
            with patch.object(sys, "argv", ["evaluate.py", "--device", "cpu", "--ar-only",
                                           "--checkpoint", str(last), "--data-dir", str(data),
                                           "--ar-out", str(out)]):
                evaluate.main()
            rows = json.loads(out.read_bytes())
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(r["acc_ratio"] == 1 and "deploy_cost" not in r for r in rows))
