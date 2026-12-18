"""Undirected sampling and balanced adjacency loss for small substrate graphs."""
import torch
from torch.nn import functional as F


def non_edges(edge_index, num_nodes):
    """All unordered non-edges of one original (unmasked) graph."""
    adjacency = torch.zeros((num_nodes, num_nodes), device=edge_index.device, dtype=torch.bool)
    u, v = edge_index
    adjacency[u, v] = True
    adjacency[v, u] = True
    pairs = torch.triu_indices(num_nodes, num_nodes, offset=1, device=edge_index.device)
    return pairs[:, ~adjacency[pairs[0], pairs[1]]]


def sample_negatives(candidates, positive_count, ratio):
    n = candidates.size(1)
    k = min(n, max(1, int(positive_count * ratio)))
    return candidates[:, torch.randperm(n, device=candidates.device)[:k]]


def edge_logits(z, pairs):
    return (z[pairs[0]] * z[pairs[1]]).sum(-1)


def recon_loss_sampled(z_nodes, edge_index, num_nodes, neg_ratio, device):
    """Single graph during online RL. The environment supplies both edge directions."""
    pos = edge_index[:, edge_index[0] < edge_index[1]]
    if pos.size(1) == 0:
        return z_nodes.sum() * 0
    neg = sample_negatives(non_edges(edge_index, num_nodes), pos.size(1), neg_ratio)
    loss = F.softplus(-edge_logits(z_nodes, pos)).mean()
    if neg.size(1):
        loss = loss + F.softplus(edge_logits(z_nodes, neg)).mean()
    return loss


def graph_losses(z, mu, logvar, batch):
    """Average within a graph first so large graphs do not dominate the batch."""
    def means(values, groups):
        total = values.new_zeros(batch.num_graphs).index_add_(0, groups, values)
        count = values.new_zeros(batch.num_graphs).index_add_(0, groups, torch.ones_like(values))
        return total / count.clamp_min(1)

    pos = edge_logits(z, batch.pos_index)
    neg = edge_logits(z, batch.neg_index)
    recon = (means(F.softplus(-pos), batch.batch[batch.pos_index[0]])
             + means(F.softplus(neg), batch.batch[batch.neg_index[0]]))
    kl = means(-0.5 * (1 + logvar - mu.square() - logvar.exp()).mean(-1), batch.batch)
    return recon, kl, pos, neg
