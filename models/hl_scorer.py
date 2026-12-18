import torch
import torch.nn as nn
from config import Config

N_OBJ_HL = 1


class HLSharedQScorer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(cfg.d_hl_input, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.q_heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(cfg.n_objectives)])

        if cfg.future_wait:
            # Two extra inputs: feasible server fraction at retry and remaining slack.
            self.wait_head = nn.Sequential(nn.Linear(cfg.d_hl_input + 2, 64), nn.ReLU(),
                                           nn.Linear(64, cfg.n_objectives))
            nn.init.zeros_(self.wait_head[-1].weight)
            nn.init.zeros_(self.wait_head[-1].bias)

    def forward(self, z_global, sfc_features, pareto_w=None):
        features = [z_global, sfc_features]
        if pareto_w is not None:
            features.append(pareto_w)
        h = self.trunk(torch.cat(features, dim=-1))
        return torch.cat([head(h) for head in self.q_heads], dim=-1)
