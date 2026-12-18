import unittest

import networkx as nx
import numpy as np
import torch

import train
from utils import SFCRequest, VNF


def request(i, arrival=0, deadline=10):
    return SFCRequest(i, 0, 1, 1, [VNF(0, 10)], deadline, arrival)


class FutureWaitTests(unittest.TestCase):
    def setUp(self):
        self.cfg = train.Config(objective="pareto", future_wait=True)
        self.env = train.NFVEnvironment(self.cfg)
        self.graph = nx.Graph()
        self.graph.add_node(0, is_function_node=True, cpu_total=10, ram_total=10,
                            hdd_total=10, proc_delay=1)
        self.graph.add_node(1, is_function_node=False, cpu_total=0, ram_total=0, hdd_total=0, proc_delay=0)
        self.graph.add_edge(0, 1, bw_total=10, delay=1)
        self.device = torch.device("cpu")

    def test_future_profile_uses_reservations_only(self):
        env = self.env
        env.reset(self.graph, [request(1, arrival=2)])
        np.testing.assert_allclose(env.future_features(0)[0], np.ones(8))
        item = (0, [1, 0], 8, 4, 6, 2, 2, 5)
        self.assertTrue(env.allocate(*item))
        np.testing.assert_allclose(env.future_features(0)[0], [1, 1, 1, 1, .2, .4, .8, .6])
        np.testing.assert_allclose(env.future_features(1)[0, :4], [.2, .4, .8, .6])
        np.testing.assert_allclose(env.future_features(5)[0], np.ones(8))
        env._rollback_resources([item])
        np.testing.assert_allclose(env.future_features(0)[0], np.ones(8))

    def test_retry_after_last_arrival_and_deadline(self):
        env = self.env
        a, b = request(0, .5), request(1, .75, 1.75)
        env.reset(self.graph, [a, b])
        self.assertFalse(env.step_time())
        env.defer_sfc(a)
        self.assertFalse(env.step_time())
        self.assertEqual(env.queue, [b])
        self.assertFalse(env.can_wait(b))
        env.remove_sfc_from_queue(b)
        env.reject_sfc(b, [])
        self.assertFalse(env.step_time())
        self.assertEqual((env.t, env.queue), (1.5, [a]))
        self.assertFalse(env.can_wait(a))
        self.assertEqual(a.arrival_time, .5)
        env.reset(self.graph, [request(0)])
        self.assertFalse(env.waited)

    def run_competition(self, wait_score):
        cfg = self.cfg
        self.env.reset(self.graph, [request(i) for i in range(3)])
        hl, ll = train.HLAgent(cfg, self.device), train.LLAgent(cfg, self.device)
        hl.epsilon = ll.epsilon = 0
        with torch.no_grad():
            hl.q_net.wait_head[-1].bias.fill_(wait_score)
        stats = train.run_episode(self.env, train.MNVGAE(cfg), hl, ll, None,
                                  train.ParetoScalarizer(cfg), cfg, self.device,
                                  train=True, fixed_weight=(.5, .5))
        return stats, hl, ll

    def test_competing_retries_and_reward(self):
        stats, hl, ll = self.run_competition(0)
        self.assertEqual((stats["wait_count"], stats["wait_success"]), (2, 1))
        self.assertEqual((stats["accepted"], stats["rejected"]), (2, 1))
        self.assertEqual(len(self.env.outcomes), 3)
        self.assertEqual(len(hl.buffer), 5)
        self.assertEqual(len(ll.buffer), 2)
        self.assertEqual(len(hl.wait_buffer), 2)
        self.assertEqual(sum(bool((y == -1).all()) for _, y in hl.wait_buffer), 1)
        rewards = [row[4] for row in hl.buffer.buf]
        self.assertEqual(sum(np.allclose(r, [-.1, -.1]) for r in rewards), 2)
        self.assertAlmostEqual(stats["hl_reward"], sum(float(r.mean()) for r in rewards), places=5)

    def test_reject_beats_unprofitable_wait(self):
        stats, hl, _ = self.run_competition(-.95)
        self.assertEqual((stats["wait_count"], stats["accepted"]), (0, 1))
        self.assertFalse(hl.wait_buffer)

    def test_scratch_learns_from_future_columns_and_wait_outcomes(self):
        # Five HL decisions and two placements are below the usual batch size.
        # Run the first update only after both retries have resolved.
        self.cfg.train.train_interval_sfc = 10
        self.cfg.qnet.batch_size = 2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            _, hl, ll = self.run_competition(0)
            self.assertEqual((hl.train_steps, ll.train_steps), (0, 0))
            self.assertEqual(len(hl.wait_buffer), 2)
            d = self.cfg.vgae.d_latent
            g = self.cfg.d_global
            node = self.cfg.d_node_repr
            columns = [
                hl.q_net.trunk[0].weight[:, 2 * d:g],
                ll.q_net.shared[0].weight[:, g + node + d:g + 2 * node],
                hl.q_net.wait_head[-1].weight,
            ]
            before = [w.detach().clone() for w in columns]
            for agent in (hl, ll):
                self.assertTrue(np.isfinite(agent.train_step()))
            for old, new in zip(before, columns):
                self.assertTrue(torch.isfinite(new).all())
                self.assertFalse(torch.equal(old, new))

    def test_future_reservation_changes_only_fused_state(self):
        self.env.reset(self.graph, [request(0)])
        model = train.MNVGAE(self.cfg)
        nodes, pooled, *_ = train.encode_graph(model, self.env, self.device, self.cfg)
        self.assertTrue(self.env.allocate(0, [0], 8, 0, t_start=2, t_end=5))
        after, global_after, *_ = train.encode_graph(model, self.env, self.device, self.cfg)
        d = self.cfg.vgae.d_latent
        torch.testing.assert_close(nodes[:, :d], after[:, :d])
        torch.testing.assert_close(pooled[:2 * d], global_after[:2 * d])
        self.assertAlmostEqual(after[0, d + 4].item(), .2)
        self.assertFalse(torch.equal(pooled[2 * d:], global_after[2 * d:]))

    def test_transfer_preserves_both_scorers(self):
        old, new = train.Config(objective="pareto"), self.cfg
        d = old.d_node_repr
        for level, agent in (("hl", train.HLAgent), ("ll", train.LLAgent)):
            original = agent(old, self.device).q_net
            upgraded = agent(new, self.device).q_net
            upgraded.load_state_dict(train._expand_policy_input(original.state_dict(), upgraded, level, new))
            nodes = torch.randn(4, d)
            extra = torch.randn(4, 8)
            scalars = torch.randn(old.qnet.d_sfc)
            weights = torch.tensor([.3, .7])
            global_state = torch.randn(2 * d)
            vnf = torch.ones(1)

            def score(model, expanded):
                z = torch.cat([nodes, extra], 1) if expanded else nodes
                g = torch.cat([global_state, extra[:2].flatten()]) if expanded else global_state
                s = torch.cat([z[0], z[1], scalars])
                if expanded:
                    s = torch.cat([s, torch.ones(1)])
                if level == "hl":
                    return model(g, s, weights)
                return model(g, z[2], z[3], vnf, s, weights)

            torch.testing.assert_close(score(original, False), score(upgraded, True))
