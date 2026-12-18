"""Auxiliary heads for pretraining only. HRL loads the encoder separately."""
import torch
from torch import nn
from torch_geometric.nn import global_mean_pool


class VGAEDecoders(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.resource = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 4), nn.Sigmoid())
        self.distance = nn.Sequential(nn.Linear(2 * latent, 64), nn.ReLU(), nn.Linear(64, 32),
                                      nn.ReLU(), nn.Linear(32, 2), nn.Sigmoid())

    def predict_distance(self, u, v):
        return self.distance(torch.cat([(u - v).abs(), u * v], dim=-1))

    def forward(self, encoder, batch, mu, generator=None):
        def mean(values, ids):
            return global_mean_pool(values, ids, size=batch.num_graphs)

        # Mask one quarter of servers (at least one per graph with servers).
        servers = batch.x[:, 12].bool()
        chosen = []
        for i in range(batch.num_graphs):
            ids = torch.where(servers & (batch.batch == i))[0]
            order = torch.randperm(len(ids), device=ids.device, generator=generator)
            chosen.append(ids[order[:max(1, round(len(ids) * .25))]])
        nodes = torch.cat(chosen)
        targets = batch.x[nodes][:, [0, 1, 2, 6]]
        masked = batch.x.clone()
        masked[nodes, :3] = 0
        masked[nodes, 6:8] = 0
        hidden, _ = encoder.encode(masked, batch.edge_index)
        resource_error = self.resource(hidden[nodes]) - targets
        resource_loss = mean(resource_error.square(), batch.batch[nodes]).mean(1)
        resource_mae = mean(resource_error.abs(), batch.batch[nodes]).mean(1)

        src, dst = batch.pair_index
        graph = batch.batch[src]
        scale = batch.scale[graph]
        error = self.predict_distance(mu[src], mu[dst]) - batch.distance / scale
        distance_loss = mean(error.square(), graph).mean(1)
        hop_mae, delay_mae = mean(error.abs() * scale, graph).unbind(1)
        return torch.stack([resource_loss, distance_loss, resource_mae, hop_mae, delay_mae], 1)
