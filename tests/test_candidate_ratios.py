import unittest

import networkx as nx
import numpy as np
import torch

import train
from utils import SFCRequest, VNF


class CandidateRatioTests(unittest.TestCase):
    def setUp(self):
        self.cfg = train.Config(objective="pareto", future_wait=True, candidate_ratios=True)
        self.env = train.NFVEnvironment(self.cfg)
        self.device = torch.device("cpu")
        self.graph = nx.Graph()
        for u, cap, delay in [(0, 10, 1), (1, 0, 0), (2, 20, 4)]:
            self.graph.add_node(u, is_function_node=bool(cap), cpu_total=cap,
                                ram_total=cap, hdd_total=cap, proc_delay=delay)
        for u in (0, 2):
            self.graph.add_edge(1, u, bw_total=50, delay=1)
        self.sfc = SFCRequest(0, 1, 1, 1, [VNF(0, 5, 2, 1), VNF(1, 4, 3, 2)], 40, 0)
        self.env.reset(self.graph, [self.sfc])

    def test_distinct_intervals_mask_and_exclusive_end(self):
        env = self.env
        # Candidate 0 finishes exactly at 2. Candidate 2 spans the whole dip.
        self.assertTrue(env.allocate(0, [0], 9, 0, t_start=2, t_end=4))
        self.assertTrue(env.allocate(2, [2], 15, 0, 10, 16, 2, 4))
        mask, placements = env.placement_options(1, self.sfc, 0, 0, [1])
        self.assertEqual(list(np.flatnonzero(mask)), [0, 2])
        self.assertEqual([placements[u][1] for u in (0, 2)], [2, 5])
        ratios = env.candidate_resource_ratios(self.sfc.vnf_sequence[0], 0, placements)
        np.testing.assert_allclose(ratios[0], [.5, .2, .1, .5, .2, .1])
        np.testing.assert_allclose(ratios[2], [.25, .1, .05, 1, .2, .25])
        self.assertFalse(ratios[1].any())

    def test_zero_demand_and_nonzero_stage_start(self):
        self.graph.nodes[0].update(ram_total=0, hdd_total=0)
        self.env.reset(self.graph, [])
        self.assertTrue(self.env.allocate(0, [0], 6, 0, t_start=2.5, t_end=4))
        ratios = self.env.candidate_resource_ratios(VNF(0, 2), 2.5, {0: ([0], 5, None)})
        np.testing.assert_allclose(ratios[0], [.5, 0, 0, .5, 0, 0])

    def test_replay_matches_online_scoring(self):
        cfg = self.cfg
        cfg.qnet.batch_size = 2
        hl = train.HLAgent(cfg, self.device)
        ll = train.LLAgent(cfg, self.device)
        hl.epsilon = ll.epsilon = 0
        online, targets = [], []
        ll.q_net.register_forward_pre_hook(lambda _, args: online.append(args[3].clone()))
        ll.target_net.register_forward_pre_hook(lambda _, args: targets.append(args[3].clone()))
        train.run_episode(self.env, train.MNVGAE(cfg), hl, ll, None,
                          train.ParetoScalarizer(cfg), cfg, self.device,
                          train=True, fixed_weight=(.5, .5))
        self.assertEqual(self.env.accepted, 1)
        self.assertEqual(len(online), 2)
        first, second = ll.buffer.buf
        for i, transition in enumerate((first, second)):
            self.assertEqual(transition[0][3].shape, (6,))
            self.assertTrue(any(torch.equal(row, transition[0][3]) for row in online[i]))
        torch.testing.assert_close(first[1][3][[0, 2]], online[1])
        self.assertTrue(np.isfinite(ll.train_step()))
        torch.testing.assert_close(targets[0], online[1])

    def test_legacy_and_wait_checkpoint_upgrade(self):
        for wait in (False, True):
            old = train.Config(objective="pareto", future_wait=wait)
            old_ll = train.LLAgent(old, self.device)
            checkpoint = dict(
                arch_cfg=dict(future_wait=wait, d_vnf=1, d_ll_input=old.d_ll_input),
                vgae=train.MNVGAE(old).state_dict(),
                hl_q=train.HLAgent(old, self.device).q_net.state_dict(),
                ll_q=old_ll.q_net.state_dict(),
            )
            restored = train.Config(objective="pareto")
            restored.restore_future_config(checkpoint["arch_cfg"])
            self.assertEqual(restored.d_ll_input, old.d_ll_input)
            ll = train.LLAgent(self.cfg, self.device)
            train._load_policy(checkpoint, self.cfg, self.env, train.MNVGAE(self.cfg),
                               train.HLAgent(self.cfg, self.device), ll,
                               train.ParetoScalarizer(self.cfg), resume=False)
            w = ll.q_net.shared[0].weight
            self.assertEqual(w.shape[1], 255)
            self.assertFalse(w[:, 160:166].any())
            torch.testing.assert_close(w[:, -2:], old_ll.q_net.shared[0].weight[:, -2:])
            torch.testing.assert_close(w, ll.target_net.shared[0].weight)
            if wait:
                torch.testing.assert_close(w[:, :160], old_ll.q_net.shared[0].weight[:, :160])
                torch.testing.assert_close(w[:, 166:], old_ll.q_net.shared[0].weight[:, 161:])
