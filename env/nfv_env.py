from __future__ import annotations

import bisect
from collections import Counter
import heapq
import math
import random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
from config import Config
from data import get_node_features_from_graph
from utils import (
    SFCRequest,
    build_substrate_network,
    compute_load_std,
    custom_dijkstra,
    generate_sfc_requests,
)
from utils.graph_generator import get_node_features


if TYPE_CHECKING:
    import torch


class NFVEnvironment:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = random.Random(cfg.train.seed)
        self._pending = Counter()
        self._finished = set()
        self.outcomes = []
        self.rejection_counts = Counter()
        self.G: nx.Graph = None
        self._all_requests: List[SFCRequest] = []
        self.queue: List[SFCRequest] = []
        self.active_embeddings: List[Dict[str, Any]] = []
        self.t: float = 0.0
        self.next_sfc_id: int = 0
        self.accepted: int = 0
        self.rejected: int = 0
        self.total_attempted: int = 0
        self._dataset_mode: bool = False
        self._req_cursor: int = 0
        self.topology_id: Optional[str] = None
        self.total_deploy_cost: float = 0.0
        self.total_node_placement_cost: float = 0.0
        self._load_std_cache: Optional[float] = None
        self._load_std_time = None
        self._edge_index_cache: Optional[np.ndarray] = None
        self._edge_index_tensor_cache: Dict[str, torch.Tensor] = {}
        self._topo_stats_cache: Dict[str, Tuple[Dict[int, Dict[int, int]], float, float]] = {}
        self._server_nodes: List[int] = []
        self._edge_bw_timelines: List[Tuple[List[float], List[float], float]] = []
        self._res_version: int = 0
        self._obs_cache_key: Optional[Tuple[bool, int, float]] = None
        self._obs_cache: Optional[Dict[str, Any]] = None
        self._op_heap: list = []
        self._op_counter: int = 0
        self._hop_dists: Dict[int, Dict[int, int]] = {}
        self._max_hop_dist: float = 1.0
        self._mean_hop_dist: float = 1.0
        self._c_cpu_max: float = 1.0
        self._c_ram_max: float = 0.0
        self._c_stor_max: float = 0.0
        self.set_normalization_scales(cfg.normalization_scales())

    def set_normalization_scales(self, scales):
        if not all(math.isfinite(value) and value > 0 for value in scales.values()):
            raise ValueError("Normalization scales must be positive and finite")
        self._sfc_bw_scale = scales["bandwidth"]
        self._sfc_fk_scale = scales["length"]
        self._sfc_dl_scale = scales["deadline"]
        self._sfc_cpu_scale = scales["sfc_cpu"]
        self._vnf_cpu_scale = scales["vnf_cpu"]
        self._max_norm_revenue = scales["revenue"]
        self.normalization_scales = dict(scales)

    @staticmethod
    def _res_query(times: List[float], values: List[float], t: float) -> float:
        if len(times) == 1 or t >= times[-1]:
            return float(values[-1])
        idx = bisect.bisect_right(times, float(t)) - 1
        if idx < 0:
            idx = 0
        return float(values[idx])

    @staticmethod
    def _res_set(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        val: float,
    ):
        t_s = float(t_start)
        t_e = float(t_end)
        if t_e <= t_s:
            return
        cur_s = NFVEnvironment._res_query(times, values, t_s)
        delta = float(val) - cur_s
        if abs(delta) < 1e-9:
            return
        cur_e = NFVEnvironment._res_query(times, values, t_e)
        idx_s = bisect.bisect_right(times, t_s)
        if idx_s == 0 or times[idx_s - 1] != t_s:
            times.insert(idx_s, t_s)
            values.insert(idx_s, cur_s)
        idx_e = bisect.bisect_right(times, t_e)
        if idx_e == 0 or times[idx_e - 1] != t_e:
            times.insert(idx_e, t_e)
            values.insert(idx_e, cur_e)
        start_idx = bisect.bisect_left(times, t_s)
        end_idx = bisect.bisect_left(times, t_e)
        for i in range(start_idx, end_idx):
            values[i] += delta
        for j in (end_idx, start_idx):
            if 0 < j < len(times) and abs(values[j] - values[j - 1]) < 1e-9:
                times.pop(j)
                values.pop(j)

    @staticmethod
    def _release_resource_timeline(
        times: List[float],
        values: List[float],
        t_start: float,
        t_end: float,
        amount: float,
    ):
        ts = float(t_start)
        te = float(t_end)
        cur = NFVEnvironment._res_query(times, values, ts)
        NFVEnvironment._res_set(times, values, ts, te, cur + float(amount))

    def _init_timelines(self):
        for _, nd in self.G.nodes(data=True):
            cpu = float(nd.get("cpu_total", 0.0))
            nd["_cpu_times"] = [0.0]
            nd["_cpu_values"] = [cpu]
            ram = float(nd.get("ram_total", 0.0))
            nd["_ram_times"] = [0.0]
            nd["_ram_values"] = [ram]
            hdd = float(nd.get("hdd_total", 0.0))
            nd["_hdd_times"] = [0.0]
            nd["_hdd_values"] = [hdd]
        for _, _, ed in self.G.edges(data=True):
            bw = float(ed.get("bw_total", 0.0))
            ed["_bw_times"] = [0.0]
            ed["_bw_values"] = [bw]
        self._res_version += 1
        self._obs_cache = None

    def reset(
        self,
        G: nx.Graph = None,
        requests: List[SFCRequest] = None,
        topology_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.accepted = 0
        self.rejected = 0
        self.total_attempted = 0
        self.total_deploy_cost = 0.0
        self.total_node_placement_cost = 0.0
        self.t = 0.0
        self.queue = []
        self._deferred = []
        self.waited = set()
        self.active_embeddings = []
        self._load_std_cache = None
        self._edge_index_cache = None
        self._edge_index_tensor_cache.clear()
        self._obs_cache_key = None
        self._obs_cache = None
        self._pending.clear()
        self._finished.clear()
        self.outcomes.clear()
        self.rejection_counts.clear()
        self.failure_context = {}
        self._op_heap = []
        self._op_counter = 0
        if G is not None and requests is not None:
            self._dataset_mode = True
            self.G = G.copy()
            self._init_timelines()
            self.topology_id = topology_id
            self._all_requests = sorted(requests, key=lambda r: r.arrival_time)
            self._req_cursor = 0
            for request in self._all_requests:
                if any(v.cpu_req <= 0 or not math.isfinite(v.cpu_req) for v in request.vnf_sequence):
                    raise ValueError("VNFs require positive finite CPU")
            self._flush_arrivals()
        else:
            self._dataset_mode = False
            self.G = build_substrate_network(self.cfg, self.rng)
            self._init_timelines()
            self.topology_id = None
            self._all_requests = []
            self.next_sfc_id = 0
            self._arrive_sfcs_random()
        self._init_scales_and_topology_stats()
        return self._get_obs()

    def _init_scales_and_topology_stats(self):
        if self.topology_id and self.topology_id in self._topo_stats_cache:
            self._hop_dists, self._max_hop_dist, self._mean_hop_dist = self._topo_stats_cache[self.topology_id]
        else:
            self._hop_dists = {u: d for u, d in nx.all_pairs_shortest_path_length(self.G)}
            all_hops = [
                dist
                for src_map in self._hop_dists.values()
                for dst, dist in src_map.items()
                if dist > 0
            ]
            self._max_hop_dist = float(max(all_hops)) if all_hops else 1.0
            self._mean_hop_dist = float(np.mean(all_hops)) if all_hops else 1.0
            if self.topology_id:
                self._topo_stats_cache[self.topology_id] = (self._hop_dists, self._max_hop_dist, self._mean_hop_dist)

        self._server_nodes = [u for u, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)]
        self._edge_bw_timelines = [
            (d["_bw_times"], d["_bw_values"], float(d["bw_total"]))
            for _, _, d in self.G.edges(data=True)
        ]

        server_nodes = [nd for _, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)]
        self._c_cpu_max = max((float(nd.get("cost_cpu", 0.0)) for nd in server_nodes), default=1.0)
        self._c_ram_max = max((float(nd.get("cost_ram", 0.0)) for nd in server_nodes), default=0.0)
        self._c_stor_max = max((float(nd.get("cost_stor", 0.0)) for nd in server_nodes), default=0.0)

    def get_hop_distance_norm(self, src: int, dst: int) -> float:
        d = self._hop_dists.get(src, {}).get(dst, self.num_nodes - 1)
        return float(d) / max(1, self.num_nodes - 1)

    def get_sfc_scalar_features(self, sfc: SFCRequest, t: Optional[float] = None) -> np.ndarray:
        q_t = self.t if t is None else float(t)
        features = sfc.to_feature_vector(
            q_t,
            bw_scale=self._sfc_bw_scale,
            fk_scale=self._sfc_fk_scale,
            dl_scale=self._sfc_dl_scale,
            cpu_scale=self._sfc_cpu_scale,
            hop_dist_norm=self.get_hop_distance_norm(sfc.source, sfc.dest),
        )

        if self.cfg.future_wait:
            return np.append(features, np.float32(sfc.sfc_id in self.waited))
        return features

    def get_vnf_cpu_norm(self, vnf) -> float:
        return float(np.clip(vnf.cpu_req / max(1e-6, self._vnf_cpu_scale), 0.0, 1.0))

    def candidate_resource_ratios(self, vnf, start, placements):
        """Snapshot before allocation, indexed by node ID. Only masked-in rows are scored."""
        ratios = np.zeros((self.num_nodes, 6), dtype=np.float32)
        demands = (("cpu", vnf.cpu_req), ("ram", vnf.ram_req), ("hdd", vnf.hdd_req))
        for node, (_, end, _) in placements.items():
            nd = self.G.nodes[node]
            for j, (name, demand) in enumerate(demands):
                if demand == 0:
                    continue  # Also covers absent RAM/HDD with zero capacity.
                times, values = nd[f"_{name}_times"], nd[f"_{name}_values"]
                now = self._res_query(times, values, start)
                minimum = self._res_min(times, values, start, end)
                # placement_options already checked the full interval for this node.
                if minimum < demand:
                    raise ValueError(f"Infeasible placement for {name} on node {node}")
                ratios[node, j] = demand / now
                ratios[node, j + 3] = demand / minimum
        return ratios

    def estimate_sfc_max_cost(self, sfc: SFCRequest) -> float:
        dc = self.cfg.deploy_cost
        node_max = sum(
            dc.w_cpu * self._c_cpu_max * v.cpu_req
            + dc.w_ram * self._c_ram_max * v.ram_req
            + dc.w_storage * self._c_stor_max * v.hdd_req
            for v in sfc.vnf_sequence
        )
        link_max = (sfc.F_k + 1) * max(1.0, self._max_hop_dist) * (
            dc.w_bw * sfc.bandwidth + dc.w_init * dc.init_cost_per_hop
        )
        return max(1e-6, float(node_max + link_max))

    def _flush_arrivals(self):
        reqs = self._all_requests
        n_reqs = len(reqs)
        cur = self._req_cursor
        t = self.t
        while cur < n_reqs and reqs[cur].arrival_time <= t:
            r = reqs[cur]
            self.queue.append(r)
            cur += 1
        self._req_cursor = cur
        self._purge_expired_queue()

    def _arrive_sfcs_random(self):
        new_sfcs = generate_sfc_requests(self.cfg, int(self.t), self.next_sfc_id, self.G, self.rng)
        self.next_sfc_id += len(new_sfcs)
        self.queue.extend(new_sfcs)
        self._purge_expired_queue()

    def _purge_expired_queue(self):
        t = self.t
        valid = []
        for q in self.queue:
            if q.deadline <= t:
                self.reject_sfc(q, [], reason="deadline", stage="queue")
            else:
                valid.append(q)
        self.queue = valid

    @staticmethod
    def _unpack_alloc(item: Tuple):
        node = item[0]
        path = item[1]
        cpu_req = item[2]
        bw = item[3]
        ram_req = item[4] if len(item) > 4 else 0.0
        hdd_req = item[5] if len(item) > 5 else 0.0
        t_start = item[6] if len(item) > 6 else None
        t_end = item[7] if len(item) > 7 else None
        return node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end

    @staticmethod
    def _res_min(times, values, t_start, t_end):
        if t_end <= t_start:
            raise ValueError("Expected a nonempty reservation interval")
        left = max(0, bisect.bisect_right(times, t_start) - 1)
        right = max(left + 1, bisect.bisect_left(times, t_end))
        return min(values[left:right])

    def _reservation_resources(self, node, path, cpu_req, bw, ram_req, hdd_req):
        nd = self.G.nodes[node]
        for name, amount in (("cpu", cpu_req), ("ram", ram_req), ("hdd", hdd_req)):
            if amount:
                yield nd["_" + name + "_times"], nd["_" + name + "_values"], amount
        edges = Counter()
        for u, v in zip(path, path[1:]):
            edges[min(u, v), max(u, v)] += 1
        for (u, v), count in edges.items():
            edge = self.G[u][v]
            yield edge["_bw_times"], edge["_bw_values"], count * bw

    def can_allocate(self, node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end):
        if not all(math.isfinite(x) and x >= 0 for x in (cpu_req, ram_req, hdd_req, bw, t_start, t_end)):
            raise ValueError("Reservation quantities and times must be finite and nonnegative")
        if t_end == t_start:
            return len(path) == 1 and not (cpu_req or ram_req or hdd_req)
        if t_end < t_start:
            raise ValueError("Reservation ends before its start")
        return all(
            self._res_min(times, values, t_start, t_end) >= amount
            for times, values, amount in self._reservation_resources(
                node, path, cpu_req, bw, ram_req, hdd_req
            )
        )

    def find_stage(self, source, target, sfc, start, held_path, vnf=None, trees=None, failures=None):
        """Try alternative routes when a link becomes unavailable mid-stage."""
        cpu, ram, hdd = (vnf.cpu_req, vnf.ram_req, vnf.hdd_req) if vnf else (0, 0, 0)
        processing = self.G.nodes[target].get("proc_delay", 0.0) + vnf.delay_at(target) if vnf else 0.0
        penalty = self.cfg.reward.lambda_penalty
        if self.cfg.train.ablation_mode == "DefaultBaseline":
            penalty = 0.0
        blocked = set()
        conflict_reason = None

        def fail(reason):
            if failures is not None:
                failures[reason] += 1
            return None

        while True:
            path = custom_dijkstra(
                self.G, source, target, sfc.bandwidth, self.cfg.reward.omega_bw,
                penalty, t=start, blocked_edges=blocked, trees=trees,
            )
            if path is None:
                if target not in self._hop_dists[source]:
                    return fail("no_path")
                return fail(conflict_reason or "bandwidth")
            delay = sum(self.G[u][v]["delay"] for u, v in zip(path, path[1:]))
            end = start + delay + processing
            if end == start:
                if vnf is None and source == target:
                    return path, end
                return fail("invalid_duration")
            if end > sfc.deadline + 1e-9 or not self.can_allocate(
                target, [target], cpu, 0, ram, hdd, start, end
            ):
                if penalty:
                    penalty = 0.0
                    blocked.clear()
                    continue
                if end > sfc.deadline + 1e-9:
                    return fail("deadline")
                return fail("schedule_conflict")

            # Earlier stages already cover [arrival, start). During this stage
            # all prior links and the new path must fit simultaneously.
            walk = held_path + path[1:]
            demand = Counter(tuple(sorted(pair)) for pair in zip(walk, walk[1:]))
            conflicts = set()
            for (u, v), count in demand.items():
                edge = self.G[u][v]
                free = self._res_min(edge["_bw_times"], edge["_bw_values"], start, end)
                if free < count * sfc.bandwidth:
                    if self.get_edge_bw_free(u, v, start) >= count * sfc.bandwidth:
                        conflict_reason = "schedule_conflict"
                    elif conflict_reason is None:
                        conflict_reason = "bandwidth"
                    conflicts.update(((u, v), (v, u)))
            if not conflicts:
                return path, end
            if penalty:
                penalty = 0.0
                continue
            failed = conflicts.intersection(zip(path, path[1:]))
            if not failed:
                return fail(conflict_reason)
            for u, v in failed:
                blocked.update(((u, v), (v, u)))

    def placement_options(self, source, sfc, index, start, held_path):
        """Filter the LL mask and keep the routes verified for each candidate."""
        vnf = sfc.vnf_sequence[index]
        resources = Counter()
        stages = Counter()
        destinations = Counter()
        mask = self.build_ll_mask(vnf.cpu_req, vnf.ram_req, vnf.hdd_req, t=start, failures=resources)
        trees = {}
        options = {}
        for node in np.flatnonzero(mask):
            node = int(node)
            stage = self.find_stage(source, node, sfc, start, held_path, vnf, trees, failures=stages)
            if stage is None:
                mask[node] = False
                continue
            path, end = stage
            destination = None
            if index == sfc.F_k - 1:
                # At end the node reservation expires, but all links stay held.
                destination = self.find_stage(node, sfc.dest, sfc, end, held_path + path[1:], failures=destinations)
                if destination is None:
                    mask[node] = False
                    continue
            options[node] = (path, end, destination)
        self.failure_context = {}
        if not options:
            primary = destinations or stages or resources
            reason = min(primary, key=lambda key: (-primary[key], key)) if primary else "no_server"
            remaining = len(self._server_nodes)
            counts = {"servers": remaining}
            for key in ("cpu", "ram", "hdd"):
                remaining -= resources[key]
                counts["after_" + key] = remaining
            self.failure_context = dict(
                reason=reason, stage="destination" if destinations else "vnf",
                stage_start=start, vnf_index=index + 1,
                after_stage=remaining - sum(stages.values()), after_destination=0,
                candidate_failures=dict(resources + stages + destinations), **counts,
            )
        return mask, options

    def allocate(
        self,
        node: int,
        path: List[int],
        cpu_req: float,
        bw: float,
        ram_req: float = 0.0,
        hdd_req: float = 0.0,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
    ):
        ts = float(self.t) if t_start is None else float(t_start)
        if t_end is None:
            adj = self.G._adj
            path_d = sum(adj[path[i]][path[i + 1]].get("delay", 0.0) for i in range(len(path) - 1)) if len(path) > 1 else 0.0
            proc_d = self.G.nodes[node].get("proc_delay", 0.0) if cpu_req > 0.0 else 0.0
            te = ts + max(1.0, path_d + proc_d)
        else:
            te = float(t_end)
        if not self.can_allocate(node, path, cpu_req, bw, ram_req, hdd_req, ts, te):
            return False
        self._pending[(node, tuple(path), cpu_req, bw, ram_req, hdd_req, ts, te)] += 1
        for times, values, amount in self._reservation_resources(node, path, cpu_req, bw, ram_req, hdd_req):
            self._res_set(times, values, ts, te, self._res_query(times, values, ts) - amount)
        if len(path) > 1:
            self._load_std_cache = None
        self._res_version += 1
        self._obs_cache = None

        return True

    def _extend_bandwidth(self, allocations, finish):
        # Each earlier path stays reserved until the last stage finishes.
        extensions = []
        for item in allocations:
            node, path, _, bw, _, _, _, end = self._unpack_alloc(item)
            if end is None or end >= finish or len(path) < 2:
                continue
            extension = (node, path, 0.0, bw, 0.0, 0.0, end, finish)
            if not self.allocate(*extension):
                self._rollback_resources(extensions)
                return None
            extensions.append(extension)
        return extensions

    def compute_embedding_delay(
        self, allocations: List[Tuple], sfc: Optional[SFCRequest] = None
    ) -> float:
        if allocations and all(len(item) >= 8 and None not in item[6:8] for item in allocations):
            return allocations[-1][7] - allocations[0][6]
        total = 0.0
        adj = self.G._adj
        nodes_data = self.G.nodes
        vnf_iter = iter(sfc.vnf_sequence) if sfc is not None else iter(())
        for item in allocations:
            node, path, cpu_req, _, _, _, _, _ = self._unpack_alloc(item)
            for i in range(len(path) - 1):
                total += adj[path[i]][path[i + 1]].get("delay", 0.0)
            if cpu_req > 0.0:
                total += nodes_data[node].get("proc_delay", 0.0)
                try:
                    total += next(vnf_iter).delay_at(node)
                except StopIteration:
                    pass
        return total

    def _release_expired_active_sfcs(self):
        t_float = float(self.t)
        changed = False
        while self._op_heap and self._op_heap[0][0] <= t_float:
            heapq.heappop(self._op_heap)
            changed = True
        self.active_embeddings = [a for a in self.active_embeddings if a["finish"] > self.t]
        if changed:
            self._load_std_cache = None

    def _get_obs(self, t: Optional[float] = None) -> Dict[str, Any]:
        q_t = self.t if t is None else float(t)
        key = (self._dataset_mode, self._res_version, q_t)
        if self._obs_cache is not None and self._obs_cache_key == key:
            return dict(self._obs_cache, queue=list(self.queue))
        obs = {
            "node_features": (
                get_node_features_from_graph(self.G, self.cfg.vgae.d_in, q_t)
                if self._dataset_mode or self.cfg.vgae.d_in == 16
                else get_node_features(self.G, self.cfg, q_t)
            ),
            "edge_index": self._build_edge_index(),
            "queue": list(self.queue),
            "t": q_t,
        }
        self._obs_cache_key = key
        self._obs_cache = obs
        return obs

    def future_features(self, t):
        """Free fraction at t+1 and minimum on [t,t+H), from current reservations."""
        features = np.zeros((self.num_nodes, 8), dtype=np.float32)

        def profile(data, name):
            total = data.get(name + "_total", 0)
            if total <= 0:
                return 0., 0.
            times, values = data[f"_{name}_times"], data[f"_{name}_values"]
            return (self._res_query(times, values, t + 1) / total,
                    self._res_min(times, values, t, t + self.cfg.future_horizon) / total)

        for u in self._server_nodes:
            for j, name in enumerate(("cpu", "ram", "hdd")):
                features[u, j], features[u, j + 4] = profile(self.G.nodes[u], name)
        for u, v, edge in self.G.edges(data=True):
            free, minimum = profile(edge, "bw")
            for node in (u, v):
                features[node, 3] += free
                features[node, 7] += minimum
        degrees = np.array([max(1, self.G.degree(u)) for u in range(self.num_nodes)])
        features[:, 3::4] /= degrees[:, None]
        return features

    def _build_edge_index(self) -> np.ndarray:
        if self._edge_index_cache is not None:
            return self._edge_index_cache
        edges = list(self.G.edges())
        if not edges:
            self._edge_index_cache = np.zeros((2, 0), dtype=np.int64)
        else:
            src = [u for u, v in edges] + [v for u, v in edges]
            dst = [v for u, v in edges] + [u for u, v in edges]
            self._edge_index_cache = np.array([src, dst], dtype=np.int64)
        return self._edge_index_cache

    def get_node_features_tensor(self, device: torch.device, t: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        import torch

        obs = self._get_obs(t=t)
        dev_key = str(device)
        ei_t = self._edge_index_tensor_cache.get(dev_key)
        if ei_t is None:
            ei_t = torch.from_numpy(obs["edge_index"]).to(device)
            self._edge_index_tensor_cache[dev_key] = ei_t
        return torch.from_numpy(obs["node_features"]).to(device), ei_t

    def get_edge_bw_free(self, u: int, v: int, t: float) -> float:
        e = self.G._adj[u][v]
        return NFVEnvironment._res_query(
            e.get("_bw_times", [0.0]),
            e.get("_bw_values", [float(e.get("bw_total", 0.0))]),
            float(t),
        )

    def get_node_cpu_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_cpu_times", [0.0]),
            nd.get("_cpu_values", [float(nd.get("cpu_total", 0.0))]),
            float(t),
        )

    def get_node_ram_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_ram_times", [0.0]),
            nd.get("_ram_values", [float(nd.get("ram_total", 0.0))]),
            float(t),
        )

    def get_node_hdd_free(self, node: int, t: float) -> float:
        nd = self.G.nodes[node]
        return NFVEnvironment._res_query(
            nd.get("_hdd_times", [0.0]),
            nd.get("_hdd_values", [float(nd.get("hdd_total", 0.0))]),
            float(t),
        )

    def build_ll_mask(
        self, cpu_req: float, ram_req: float = 0.0, hdd_req: float = 0.0, t: float = None, failures=None
    ) -> np.ndarray:
        mask = np.zeros(self.G.number_of_nodes(), dtype=bool)
        t = self.t if t is None else t
        nodes_iter = self._server_nodes if self._server_nodes else [
            u for u, nd in self.G.nodes(data=True) if nd.get("is_function_node", False)
        ]
        for u in nodes_iter:
            if self.get_node_cpu_free(u, t) < cpu_req:
                reason = "cpu"
            elif ram_req > 0 and self.get_node_ram_free(u, t) < ram_req:
                reason = "ram"
            elif hdd_req > 0 and self.get_node_hdd_free(u, t) < hdd_req:
                reason = "hdd"
            else:
                mask[u] = True
                continue
            if failures is not None:
                failures[reason] += 1
        return mask

    def _consume_pending(self, item):
        node, path, cpu, bw, ram, hdd, start, end = self._unpack_alloc(item)
        if start is None:
            start = self.t
        if end is None:
            delay = sum(self.G[u][v].get("delay", 0.0) for u, v in zip(path, path[1:]))
            processing = self.G.nodes[node].get("proc_delay", 0.0) if cpu else 0.0
            end = start + max(1.0, delay + processing)
        key = (node, tuple(path), cpu, bw, ram, hdd, start, end)
        if not self._pending[key]:
            return None
        self._pending[key] -= 1
        if not self._pending[key]:
            del self._pending[key]
        return key

    def _rollback_resources(self, allocations):
        for item in allocations:
            key = self._consume_pending(item)
            if key is None:
                continue
            node, path, cpu_req, bw, ram_req, hdd_req, ts, te = key
            for times, values, amount in self._reservation_resources(node, path, cpu_req, bw, ram_req, hdd_req):
                self._release_resource_timeline(times, values, ts, te, amount)
        self._load_std_cache = None
        self._res_version += 1
        self._obs_cache = None

    def get_load_std(self, t: Optional[float] = None) -> float:
        q_t = self.t if t is None else float(t)
        if q_t == self.t:
            if self._load_std_cache is None or self._load_std_time != q_t:
                self._load_std_time = q_t
                self._load_std_cache = self._compute_load_std_fast(q_t)
            return self._load_std_cache
        return self._compute_load_std_fast(q_t)

    def _compute_load_std_fast(self, t: float) -> float:
        if len(self._edge_bw_timelines) < 2:
            return compute_load_std(self.G, t)
        res_query = self._res_query
        utils = [1.0 - res_query(bt, bv, t) / tot for bt, bv, tot in self._edge_bw_timelines]
        return float(np.std(utils, ddof=1))

    def _node_placement_cost(self, allocations: List[Tuple]) -> float:
        total = 0.0
        nodes_data = self.G.nodes
        for item in allocations:
            node, _, cpu_req, _, ram_req, hdd_req, _, _ = self._unpack_alloc(item)
            if cpu_req > 0.0:
                nd = nodes_data[node]
                total += (
                    nd.get("cost_cpu", 1.0) * cpu_req
                    + nd.get("cost_ram", 1.0) * ram_req
                    + nd.get("cost_stor", 1.0) * hdd_req
                )
        return total

    def commit_sfc(self, sfc: SFCRequest, allocations: List[Tuple], deploy_cost: float = 0.0):
        if sfc.sfc_id in self._finished:
            return False
        finish = self._unpack_alloc(allocations[-1])[7] if allocations else None
        if finish is None:
            finish = self.t + self.compute_embedding_delay(allocations, sfc)
        extensions = None
        if finish <= sfc.deadline + 1e-9:
            extensions = self._extend_bandwidth(allocations, finish)
        if extensions is None:
            reason = "deadline" if finish > sfc.deadline + 1e-9 else "schedule_conflict"
            self.reject_sfc(sfc, allocations, reason=reason, stage="commit", stage_start=finish)
            return False
        for item in [*allocations, *extensions]:
            self._consume_pending(item)
        self._finished.add(sfc.sfc_id)
        self.active_embeddings.append({"sfc_id": sfc.sfc_id, "finish": finish})
        for item in allocations:
            node, path, cpu, bw, _, _, _, end = self._unpack_alloc(item)
            if cpu > 0:
                heapq.heappush(self._op_heap, (end if end is not None else finish, self._op_counter, "cpu"))
                self._op_counter += 1
            if len(path) > 1:
                heapq.heappush(self._op_heap, (finish, self._op_counter, "link"))
                self._op_counter += 1
        self._record_outcome(sfc, "accepted", stage="commit")
        self.accepted += 1
        self.total_attempted += 1
        self.total_deploy_cost += deploy_cost
        if not self.cfg.ar_only:
            self.total_node_placement_cost += self._node_placement_cost(allocations)
        return True

    def _record_outcome(self, sfc, reason, **details):
        self.outcomes.append(dict(
            sfc_id=sfc.sfc_id, arrival=sfc.arrival_time, decision_time=self.t,
            waited=int(sfc.sfc_id in self.waited),
            deadline=sfc.deadline, length=sfc.F_k, reason=reason, **details,
        ))

    def reject_sfc(self, sfc: SFCRequest, allocations: List[Tuple],
                   reason="schedule_conflict", stage="allocation", **details):
        if sfc.sfc_id in self._finished:
            return
        self._finished.add(sfc.sfc_id)
        self._rollback_resources(allocations)
        self.rejection_counts[reason] += 1
        self._record_outcome(sfc, reason, stage=stage, **details)
        self.rejected += 1
        self.total_attempted += 1

    def norm_revenue(self, sfc: SFCRequest) -> float:
        rc = self.cfg.reward
        return (
            rc.mu_cpu * sfc.total_cpu_req() + rc.mu_bw * sfc.bandwidth * (sfc.F_k + 1)
        ) / max(1, sfc.F_k)

    def can_wait(self, sfc):
        retry = self.t + 1
        return (self.cfg.future_wait and sfc.sfc_id not in self.waited
                and not sfc.is_expired(retry) and not self._pending
                and (self._dataset_mode or retry < self.cfg.train.episode_horizon)
                and any(q is sfc for q in self.queue))

    def defer_sfc(self, sfc):
        if not self.can_wait(sfc):
            raise ValueError("Invalid WAIT action")
        self.remove_sfc_from_queue(sfc)
        self.waited.add(sfc.sfc_id)
        heapq.heappush(self._deferred, (self.t + 1, len(self.waited), sfc))

    def _wake_deferred(self):
        while self._deferred and self._deferred[0][0] <= self.t:
            self.queue.append(heapq.heappop(self._deferred)[2])

    def _next_event_time(self) -> Optional[float]:
        times = []
        if self._deferred:
            times.append(self._deferred[0][0])
        if self._op_heap:
            times.append(self._op_heap[0][0])
        if self._dataset_mode and self._req_cursor < len(self._all_requests):
            times.append(float(self._all_requests[self._req_cursor].arrival_time))
        return min(times) if times else None

    def step_time(self) -> bool:
        self._purge_expired_queue()
        if self.queue:
            return False
        self._load_std_cache = None
        if self._dataset_mode:
            if not self._deferred and self._req_cursor >= len(self._all_requests):
                return True
            self.t = self._next_event_time()
            self._release_expired_active_sfcs()
            self._flush_arrivals()
            self._wake_deferred()
            return not self.queue and not self._deferred and self._req_cursor == len(self._all_requests)

        self.t = float(math.floor(self.t) + 1)
        self._release_expired_active_sfcs()
        if self.t >= self.cfg.train.episode_horizon:
            return True
        self._wake_deferred()
        if int(self.t) % self.cfg.sfc.arrival_interval == 0:
            self._arrive_sfcs_random()
        return False

    def remove_sfc_from_queue(self, sfc: SFCRequest):
        self.queue = [q for q in self.queue if q.sfc_id != sfc.sfc_id]

    def acceptance_ratio(self) -> float:
        return (self.accepted / self.total_attempted) if self.total_attempted > 0 else 0.0

    @property
    def num_nodes(self) -> int:
        return self.G.number_of_nodes()
