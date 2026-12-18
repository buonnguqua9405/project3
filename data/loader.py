import json
import re
import math
import os
import glob
import hashlib
import bisect
from functools import lru_cache
from typing import List, Tuple, Dict
import numpy as np
import networkx as nx
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.graph_generator import SFCRequest, VNF


def _query_sparse(times: list[float], values: list[float], t: float) -> float:
    if len(times) == 1 or t >= times[-1]:
        return values[-1]
    idx = bisect.bisect_right(times, t) - 1
    if idx < 0:
        idx = 0
    return values[idx]


def _node_id(name) -> int:
    if isinstance(name, int):
        return name
    match = re.search(r"\d+", str(name))
    if match:
        return int(match.group())
    try:
        return int(name)
    except ValueError:
        raise ValueError(f"Cannot extract node ID from: '{name}'")


def compute_topology_id(V_raw: dict, E_raw: list) -> str:
    node_sig = sorted(V_raw.keys(), key=lambda x: _node_id(x))
    edge_sig = sorted((_node_id(e["u"]), _node_id(e["v"])) for e in E_raw)
    payload = json.dumps({"n": node_sig, "e": edge_sig}, sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()[:16]


def _validate_demands(data):
    def check(value, field, positive=False):
        value = float(value)
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"Invalid {field} value {value}")

    for node in data["V"].values():
        for key in ("c_v", "r_v", "h_v", "d_v"):
            check(node.get(key, 0), key)
    for edge in data["E"]:
        check(edge["b_l"], "b_l", positive=True)
        check(edge["d_l"], "d_l")
    for vnf in data["F"]:
        check(vnf["c_f"], "c_f", positive=True)
        for key in ("r_f", "h_f"):
            check(vnf.get(key, 0), key)
        for delay in (vnf.get("d_f") or {}).values():
            check(delay, "d_f")
    for request in data.get("R", []):
        for key in ("T", "b_r", "d_max"):
            check(request[key], key)
        if any(not 0 <= idx < len(data["F"]) for idx in request["F_r"]):
            raise ValueError("VNF index outside catalogue")


def parse_episode(path: str) -> Tuple[nx.Graph, List[SFCRequest], List[Dict], str]:
    with open(path, "r") as f:
        data = json.load(f)
    _validate_demands(data)
    V_raw = data["V"]
    E_raw = data["E"]
    F_raw = data["F"]
    R_raw = data["R"]
    topology_id = compute_topology_id(V_raw, E_raw)
    G = nx.Graph()
    node_names = sorted(V_raw.keys(), key=lambda x: _node_id(x))
    for name in node_names:
        uid = _node_id(name)
        nd = V_raw[name]
        is_server = bool(nd.get("server", False))
        cpu = float(nd["c_v"]) if is_server else 0.0
        ram = float(nd.get("r_v", 0)) if is_server else 0.0
        hdd = float(nd.get("h_v", 0)) if is_server else 0.0
        G.add_node(
            uid,
            cpu_total=cpu,
            cpu_free=cpu,
            ram_total=ram,
            ram_free=ram,
            hdd_total=hdd,
            hdd_free=hdd,
            _cpu_times=[0.0],
            _cpu_values=[cpu],
            _ram_times=[0.0],
            _ram_values=[ram],
            _hdd_times=[0.0],
            _hdd_values=[hdd],
            is_function_node=is_server,
            proc_delay=float(nd.get("d_v", 0.0)) if is_server else 0.0,
            cost_cpu=float(nd.get("cost_c", 1.0)) if is_server else 0.0,
            cost_ram=float(nd.get("cost_r", 1.0)) if is_server else 0.0,
            cost_stor=float(nd.get("cost_h", 1.0)) if is_server else 0.0,
        )
    for e in E_raw:
        u = _node_id(e["u"])
        v = _node_id(e["v"])
        bw = float(e["b_l"])
        dl = float(e["d_l"])
        G.add_edge(u, v, bw_total=bw, bw_free=bw, _bw_times=[0.0], _bw_values=[bw], delay=dl)
    requests: List[SFCRequest] = []
    for idx, r in enumerate(R_raw):
        arrival = float(r["T"])
        d_max = float(r["d_max"])
        deadline = arrival + d_max
        src = _node_id(r["st_r"])
        dst = _node_id(r["d_r"])
        bw = float(r["b_r"])
        vnf_seq: List[VNF] = []
        for fi, f_idx in enumerate(r["F_r"]):
            ftype = F_raw[f_idx]
            raw_df = ftype.get("d_f") or {}
            delay_by_node = {_node_id(k): float(v) for k, v in raw_df.items()}
            vnf_seq.append(
                VNF(
                    vnf_id=int(f_idx),
                    cpu_req=float(ftype["c_f"]),
                    ram_req=float(ftype.get("r_f", 0.0)),
                    hdd_req=float(ftype.get("h_f", 0.0)),
                    delay_by_node=delay_by_node,
                )
            )
        requests.append(
            SFCRequest(
                sfc_id=idx,
                source=src,
                dest=dst,
                bandwidth=bw,
                vnf_sequence=vnf_seq,
                deadline=deadline,
                arrival_time=arrival,
            )
        )
    requests.sort(key=lambda r: r.arrival_time)
    return G, requests, F_raw, topology_id


@lru_cache(maxsize=256)
def structural_features(n, links):
    """Cache by actual adjacency and delays, including validation edge masks."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_weighted_edges_from(links)
    between = nx.betweenness_centrality(graph, weight=None)
    close = nx.closeness_centrality(graph)
    cluster = nx.clustering(graph)
    scale = max(1e-9, max((d for _, _, d in links), default=0))
    return np.array([
        [graph.degree(u) / max(n - 1, 1), between[u], close[u], cluster[u],
         sum(e["weight"] for e in graph[u].values()) / max(1, graph.degree(u)) / scale]
        for u in range(n)], dtype=np.float32)


def _features16(graph, t):
    n = len(graph)
    x = np.zeros((n, 16), dtype=np.float32)
    for u, nd in graph.nodes(data=True):
        for i, name in enumerate(("cpu", "ram", "hdd")):
            total = nd.get(name + "_total", 0.)
            if total > 0:
                x[u, i] = _query_sparse(nd.get(f"_{name}_times", [0.]),
                                        nd.get(f"_{name}_values", [total]), t) / total
                x[u, i + 3] = total
        x[u, 12:15] = nd["is_function_node"], nd.get("proc_delay", 0.), nd.get("cost_cpu", 0.)
    for j in (3, 4, 5, 13, 14):
        x[:, j] /= max(float(x[:, j].max()), 1e-9)
    links = []
    for u, v, edge in graph.edges(data=True):
        links.append((u, v, float(edge["delay"])))
    x[:, [8, 9, 10, 11, 15]] = structural_features(n, tuple(links))
    for u in graph:
        free = [_query_sparse(e.get("_bw_times", [0.]), e.get("_bw_values", [e["bw_total"]]), t)
                / e["bw_total"] for e in graph[u].values()]
        if free:
            x[u, 6:8] = sum(free) / len(free), min(free)
    return x


def get_node_features_from_graph(G: nx.Graph, d_in: int = 8, t: float = 0.0) -> np.ndarray:
    if d_in == 16:
        return _features16(G, t)
    nodes = sorted(G.nodes())
    n = len(nodes)
    node_idx = {u: i for i, u in enumerate(nodes)}
    cpu_totals = np.array([G.nodes[u]["cpu_total"] for u in nodes], dtype=np.float32)
    cpu_frees = np.array([
        _query_sparse(
            G.nodes[u].get("_cpu_times", [0.0]),
            G.nodes[u].get("_cpu_values", [G.nodes[u]["cpu_total"]]),
            float(t),
        )
        for u in nodes
    ], dtype=np.float32)
    is_fn = np.array(
        [float(G.nodes[u]["is_function_node"]) for u in nodes], dtype=np.float32
    )
    proc_delays = np.array(
        [G.nodes[u].get("proc_delay", 0.0) for u in nodes], dtype=np.float32
    )
    cost_cpus = np.array(
        [G.nodes[u].get("cost_cpu", 0.0) for u in nodes], dtype=np.float32
    )
    cpu_max = cpu_totals.max() if cpu_totals.max() > 0 else 1.0
    cpu_util = np.where(
        cpu_totals > 0, 1.0 - cpu_frees / np.where(cpu_totals > 0, cpu_totals, 1.0), 0.0
    )
    cpu_free_norm = cpu_frees / cpu_max
    cpu_total_norm = cpu_totals / cpu_max
    degrees = np.array([G.degree(u) for u in nodes], dtype=np.float32)
    degree_norm = degrees / max(1, n - 1)
    avg_bw_util = np.zeros(n, dtype=np.float32)
    for u, v, d in G.edges(data=True):
        bw_total = float(d.get("bw_total", 0.0))
        bw_free = _query_sparse(
            d.get("_bw_times", [0.0]),
            d.get("_bw_values", [bw_total]),
            float(t),
        )
        util = 1.0 - bw_free / bw_total if bw_total > 0 else 0.0
        i, j = node_idx[u], node_idx[v]
        avg_bw_util[i] += util
        avg_bw_util[j] += util
    np.divide(avg_bw_util, degrees, out=avg_bw_util, where=degrees > 0)
    fn_mask = is_fn > 0.5
    proc_max = float(proc_delays[fn_mask].max()) if np.any(fn_mask) else 0.0
    cost_max = float(cost_cpus[fn_mask].max()) if np.any(fn_mask) else 0.0
    proc_delay_norm = (
        np.where(fn_mask & (proc_max > 1e-12), proc_delays / max(proc_max, 1e-12), 0.0)
    ).astype(np.float32)
    cost_cpu_norm = (
        np.where(fn_mask & (cost_max > 1e-12), cost_cpus / max(cost_max, 1e-12), 0.0)
    ).astype(np.float32)
    feats = np.stack(
        [
            cpu_util,
            cpu_free_norm,
            cpu_total_norm,
            is_fn,
            avg_bw_util,
            degree_norm,
            proc_delay_norm,
            cost_cpu_norm,
        ],
        axis=1,
    )
    if d_in > 8:
        pad = np.zeros((n, d_in - 8), dtype=np.float32)
        feats = np.concatenate([feats, pad], axis=1)
    return feats[:, :d_in]


def discover_episodes(data_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(data_dir, "episode_*.json")))


def train_test_split(
    paths: List[str], train_ratio: float = 0.8
) -> Tuple[List[str], List[str]]:
    n_train = max(1, int(len(paths) * train_ratio))
    return paths[:n_train], paths[n_train:]


def parse_topology(path: str) -> Tuple[nx.Graph, List[Dict], str]:
    with open(path, "r") as f:
        data = json.load(f)
    _validate_demands(data)
    V_raw = data["V"]
    E_raw = data["E"]
    F_raw = data.get("F", [])
    topology_id = compute_topology_id(V_raw, E_raw)

    G = nx.Graph()
    node_names = sorted(V_raw.keys(), key=lambda x: _node_id(x))
    for name in node_names:
        uid = _node_id(name)
        nd = V_raw[name]
        is_server = bool(nd.get("server", False))
        cpu = float(nd["c_v"]) if is_server else 0.0
        ram = float(nd.get("r_v", 0)) if is_server else 0.0
        hdd = float(nd.get("h_v", 0)) if is_server else 0.0
        G.add_node(
            uid,
            cpu_total=cpu,
            cpu_free=cpu,
            ram_total=ram,
            ram_free=ram,
            hdd_total=hdd,
            hdd_free=hdd,
            _cpu_times=[0.0],
            _cpu_values=[cpu],
            _ram_times=[0.0],
            _ram_values=[ram],
            _hdd_times=[0.0],
            _hdd_values=[hdd],
            is_function_node=is_server,
            proc_delay=float(nd.get("d_v", 0.0)) if is_server else 0.0,
            cost_cpu=float(nd.get("cost_c", 1.0)) if is_server else 0.0,
            cost_ram=float(nd.get("cost_r", 1.0)) if is_server else 0.0,
            cost_stor=float(nd.get("cost_h", 1.0)) if is_server else 0.0,
        )
    for e in E_raw:
        u = _node_id(e["u"])
        v = _node_id(e["v"])
        bw = float(e["b_l"])
        dl = float(e["d_l"])
        G.add_edge(u, v, bw_total=bw, bw_free=bw, _bw_times=[0.0], _bw_values=[bw], delay=dl)

    return G, F_raw, topology_id


def save_topology(path: str, G: nx.Graph, F_raw: List[Dict]):
    nodes = sorted(G.nodes())
    V = {}
    for u in nodes:
        nd = G.nodes[u]
        if nd.get("is_function_node", False):
            V[f"v{u}"] = {
                "server": True,
                "c_v": nd["cpu_total"],
                "r_v": nd.get("ram_total", 0.0),
                "h_v": nd.get("hdd_total", 0.0),
                "d_v": nd.get("proc_delay", 0.0),
                "cost_c": nd.get("cost_cpu", 1.0),
                "cost_r": nd.get("cost_ram", 1.0),
                "cost_h": nd.get("cost_stor", 1.0),
            }
        else:
            V[f"v{u}"] = {"server": False}

    E = []
    for u, v, d in G.edges(data=True):
        E.append({"u": f"v{u}", "v": f"v{v}", "b_l": d["bw_total"], "d_l": d["delay"]})

    data = {"V": V, "E": E, "F": F_raw, "R": []}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
