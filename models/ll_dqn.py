import torch
import torch.nn as nn
from config import Config

N_OBJ = 1


class LLNodeScorer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(cfg.d_ll_input, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.q_heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(cfg.n_objectives)])

    def forward(
        self, z_global, z_prev_node, z_cand_node, vnf_features, sfc_features, pareto_w=None
    ):
        features = [z_global, z_prev_node, z_cand_node, vnf_features, sfc_features]
        if pareto_w is not None:
            features.append(pareto_w)
        h = self.shared(torch.cat(features, dim=-1))
        return torch.cat([head(h) for head in self.q_heads], dim=-1)
