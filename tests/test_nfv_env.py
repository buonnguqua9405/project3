import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from config import Config
from data import parse_episode
from env import NFVEnvironment
from utils import MetricsTracker, SFCRequest, VNF


def request(index=0, arrival=0, deadline=10, bandwidth=4):
    return SFCRequest(index, 0, 2, bandwidth, [VNF(0, 2, 1, 1)], deadline, arrival)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.graph = nx.Graph()
        for node in range(3):
            self.graph.add_node(node, is_function_node=True, cpu_total=10,
                                ram_total=10, hdd_total=10, proc_delay=1)
        for u, v, delay in [(0, 1, 1), (1, 2, 1), (0, 2, 3)]:
            self.graph.add_edge(u, v, bw_total=10, delay=delay)
        self.env = NFVEnvironment(Config())
        self.env.reset(self.graph, [])

    def test_interval_and_rollback(self):
        env = self.env
        for field in (2, 3, 4, 5):
            with self.subTest(field=field):
                env.reset(self.graph, [])
                first = [1, [0, 1], 1, 1, 1, 1, 5, 8]
                first[field] = 8
                second = [1, [0, 1], 1, 1, 1, 1, 3, 9]
                second[field] = 5
                self.assertTrue(env.allocate(*first))
                self.assertFalse(env.allocate(*second))
                self.assertTrue(env.allocate(*second[:-2], 3, 5))
                self.assertTrue(env.allocate(*second[:-2], 8, 9))
                env._rollback_resources([first])
                env._rollback_resources([first])
                self.assertEqual(env.get_node_cpu_free(1, 6), 10)
                self.assertEqual(env.get_edge_bw_free(0, 1, 6), 10)
                self.assertEqual(env.get_node_ram_free(1, 6), 10)
                self.assertEqual(env.get_node_hdd_free(1, 6), 10)

    def test_rejection_accounting_and_reset(self):
        expired, active = request(0, deadline=0), request(1)
        for node, resource in enumerate(("cpu", "ram", "hdd")):
            self.graph.nodes[node][resource + "_total"] = 0
        env = self.env
        env.reset(self.graph, [expired, active])
        mask, _ = env.placement_options(0, active, 0, 0, [0])
        self.assertFalse(mask.any())
        env.reject_sfc(active, [], **env.failure_context)
        env.reject_sfc(active, [])
        self.assertEqual(env.rejection_counts, {"deadline": 1, "cpu": 1})
        self.assertEqual(env.total_attempted, 2)
        row = env.outcomes[-1]
        self.assertEqual(row["candidate_failures"], {"cpu": 1, "ram": 1, "hdd": 1})
        self.assertEqual([row["after_" + k] for k in ("cpu", "ram", "hdd")], [2, 1, 0])
        env.reset(self.graph, [])
        self.assertFalse(env.outcomes)
        self.assertFalse(env.rejection_counts)

    def test_route_rejection_reasons(self):
        for node in (0, 2):
            self.graph.nodes[node]["is_function_node"] = False
        for reason in ("deadline", "bandwidth", "schedule_conflict", "no_path"):
            with self.subTest(reason=reason):
                sfc = request(deadline=2.5 if reason == "deadline" else 10)
                if reason == "no_path":
                    self.graph.remove_edges_from(list(self.graph.edges))
                self.env.reset(self.graph, [sfc])
                if reason in ("bandwidth", "schedule_conflict"):
                    start = 0 if reason == "bandwidth" else 1
                    self.env.allocate(1, [1, 0, 2], 0, 9, t_start=start, t_end=8)
                mask, _ = self.env.placement_options(0, sfc, 0, 0, [0])
                self.assertFalse(mask.any())
                self.assertEqual(self.env.failure_context["reason"], reason)
                if reason == "deadline":
                    self.assertEqual(self.env.failure_context["stage"], "destination")

    def test_fractional_arrival_and_deadline(self):
        data = {
            "V": {"0": {"server": True, "c_v": 10}},
            "E": [],
            "F": [{"c_f": 2}],
            "R": [{"T": 1.25, "d_max": 1.5, "F_r": [0], "st_r": 0, "d_r": 0, "b_r": 1}],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episode.json"
            path.write_text(json.dumps(data))
            graph, requests, _, _ = parse_episode(path)
            data["F"][0]["c_f"] = 0
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                parse_episode(path)
        for finish, accepted in [(2.75, True), (2.76, False)]:
            self.env.reset(graph, requests)
            self.assertFalse(self.env.queue)
            self.assertFalse(self.env.step_time())
            self.assertEqual(self.env.t, 1.25)
            self.assertEqual(requests[0].deadline, 2.75)
            part = (0, [0], 2, 1, 0, 0, 1.25, finish)
            self.assertTrue(self.env.allocate(*part))
            self.assertEqual(self.env.commit_sfc(requests[0], [part]), accepted)
            self.assertEqual(self.env.get_node_cpu_free(0, 2), 8 if accepted else 10)

    def test_last_arrival_and_bandwidth_lifetime(self):
        env = self.env
        first, last = request(), request(1, 1.25, 1.75)
        env.reset(self.graph, [first, last])
        parts = [(1, [0, 1], 2, 4, 1, 1, 0, 2), (2, [1, 2], 0, 4, 0, 0, 2, 3)]
        for part in parts:
            self.assertTrue(env.allocate(*part))
        self.assertTrue(env.commit_sfc(first, parts))
        env.remove_sfc_from_queue(first)
        self.assertFalse(env.step_time())
        self.assertEqual(env.t, 1.25)
        self.assertEqual(env.queue, [last])
        self.assertEqual(env.get_node_cpu_free(1, 2), 10)
        self.assertEqual(env.get_edge_bw_free(0, 1, 2.5), 6)
        self.assertEqual(env.get_edge_bw_free(0, 1, 3), 10)

    def test_extension_conflict_rolls_back_only_new_sfc(self):
        env = self.env
        self.assertTrue(env.allocate(1, [0, 1], 0, 8, t_start=2, t_end=4))
        parts = [(1, [0, 1], 2, 4, 1, 1, 0, 2), (2, [1, 2], 0, 4, 0, 0, 2, 3)]
        for part in parts:
            self.assertTrue(env.allocate(*part))
        self.assertFalse(env.commit_sfc(request(), parts))
        self.assertEqual(env.get_edge_bw_free(0, 1, 2.5), 2)
        self.assertEqual(env.get_node_cpu_free(1, 1), 10)
        self.assertEqual(env.get_edge_bw_free(1, 2, 2.5), 10)
        self.assertEqual((env.accepted, env.rejected), (0, 1))

    def test_last_mask_checks_destination_without_mutating_resources(self):
        self.graph.nodes[0]["is_function_node"] = False
        self.graph.nodes[2]["proc_delay"] = 3
        sfc = request(deadline=3)
        self.env.reset(self.graph, [sfc])
        before = copy.deepcopy(self.env.G)
        mask, options = self.env.placement_options(0, sfc, 0, 0, [0])
        self.assertEqual(mask.tolist(), [False, True, False])
        self.assertEqual(options[1], ([0, 1], 2, ([1, 2], 3)))
        sfc.deadline = 2.5
        mask, options = self.env.placement_options(0, sfc, 0, 0, [0])
        self.assertFalse(mask.any())
        self.assertFalse(options)
        self.assertTrue(nx.utils.graphs_equal(before, self.env.G))
        self.assertFalse(self.env._pending)

    def test_last_mask_counts_return_traffic_and_local_destination(self):
        self.graph.remove_edge(0, 2)
        sfc = request(bandwidth=6)
        sfc.dest = 0
        self.env.reset(self.graph, [sfc])
        mask, options = self.env.placement_options(0, sfc, 0, 0, [0])
        self.assertTrue(mask[0])
        self.assertEqual(options[0][2], ([0], 1))
        self.assertFalse(mask[1])
        sfc.bandwidth = 5
        mask, _ = self.env.placement_options(0, sfc, 0, 0, [0])
        self.assertTrue(mask[1])

    def test_alternative_route_and_repeated_edge(self):
        env = self.env
        env.allocate(1, [0, 1], 0, 8, t_start=1, t_end=4)
        sfc = request(bandwidth=5)
        self.assertEqual(env.find_stage(0, 2, sfc, 0, [0], sfc.vnf_sequence[0]), ([0, 2], 4))
        self.assertEqual(env.find_stage(0, 2, sfc, 0, [0]), ([0, 2], 3))
        self.assertFalse(env.allocate(0, [0, 1, 0], 0, 6, t_start=5, t_end=6))

    def test_invalid_demands_and_empty_destination(self):
        for cpu in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.env.allocate(0, [0], cpu, 0)
        self.assertFalse(self.env.allocate(0, [0], 11, 0, t_start=0, t_end=0))
        self.assertTrue(self.env.allocate(0, [0], 0, 3, t_start=0, t_end=0))

    def test_observation_and_normalization(self):
        env = self.env
        current = request()
        env.reset(self.graph, [current])
        before = env.get_sfc_scalar_features(current)
        env.remove_sfc_from_queue(current)
        self.assertEqual(env._get_obs()["queue"], [])
        env.reset(self.graph, [current, request(1, 2, 10, 200)])
        self.assertEqual(before.tolist(), env.get_sfc_scalar_features(current).tolist())
        env.allocate(1, [0, 1], 0, 5, t_start=0, t_end=1)
        self.assertGreater(env.get_load_std(), 0)
        env.remove_sfc_from_queue(current)
        env.step_time()
        self.assertEqual(env.get_load_std(), 0)

    def test_random_graph(self):
        obs = self.env.reset()
        self.assertEqual(obs["node_features"].shape[0], self.env.num_nodes)
        self.assertTrue(self.env.build_ll_mask(1, 1, 1).any())

    def test_cached_routes_match_independent_search(self):
        env = self.env
        env.allocate(1, [0, 1], 0, 8, t_start=1, t_end=4)
        sfc = request(bandwidth=5)
        trees = {}
        for node in self.graph:
            args = (0, node, sfc, 0, [0], sfc.vnf_sequence[0])
            self.assertEqual(env.find_stage(*args, trees=trees), env.find_stage(*args))

    def test_time_weighted_utilization(self):
        env = self.env
        for node in range(3):
            env.allocate(node, [node], 10, 0, t_start=0, t_end=1)
        env.t = 2
        stats = dict.fromkeys(("hl_reward", "ll_reward", "vgae_loss", "hl_loss",
                               "ll_loss", "accepted", "rejected", "acceptance_ratio"), 0)
        result = MetricsTracker().flush_episode(0, env, stats)
        self.assertAlmostEqual(result.avg_cpu_util, 0.5)
