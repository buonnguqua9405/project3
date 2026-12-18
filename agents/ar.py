"""Scalar Double DQN for finite episodes with variable sets of legal actions."""
import random

import torch
from torch.nn import functional as F


def stack_inputs(rows, device, *, candidates=False):
    combine = torch.cat if candidates else torch.stack
    return tuple(combine(column).to(device) for column in zip(*rows))


@torch.no_grad()
def ar_targets(agent, batch, expand_next, *, placement):
    # HL spans all decisions in the episode. LL terminates at the end of one SFC.
    # Do not discount later successes, including those after WAIT.
    targets = torch.tensor([r for _, _, r, _ in batch], dtype=torch.float32, device=agent.device)
    indices, candidates = [], []
    for i, (_, following, _, done) in enumerate(batch):
        if done or following is None:
            continue
        rows = expand_next(following)
        if rows is not None and len(rows[0]):
            indices.append(i)
            candidates.append(rows)
    if candidates:
        inputs = stack_inputs(candidates, agent.device, candidates=True)
        scores = agent.q_net(*inputs).flatten().cpu().numpy()
        # Pick the best valid action with the online scorer, value it with the target.
        best, offset = [], 0
        for rows in candidates:
            count = len(rows[0])
            best.append(offset + int(scores[offset:offset + count].argmax()))
            offset += count
        future = agent.target_net(*(x[best] for x in inputs)).flatten()
        targets[indices] += future.clamp(0, 1) if placement else future.clamp_min(0)
    return targets


def train_ar(agent, batch, expand_next, *, placement=False):
    agent.q_net.train()
    inputs = stack_inputs([s for s, _, _, _ in batch], agent.device)
    predictions = agent.q_net(*inputs).flatten()
    targets = ar_targets(agent, batch, expand_next, placement=placement)
    loss = F.smooth_l1_loss(predictions, targets)
    if not placement and agent.wait_buffer:
        # Auxiliary prediction of the binary retry outcome. Never add it to HL return.
        samples = random.sample(agent.wait_buffer, min(len(batch), len(agent.wait_buffer)))
        contexts, outcomes = zip(*samples)
        retry = agent.q_net.wait_head(torch.stack(contexts).to(agent.device)).flatten()
        loss = loss + F.mse_loss(retry, retry.new_tensor(outcomes))
    agent.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.q_net.parameters(), 10.0)
    agent.optimizer.step()
    agent.train_steps += 1
    if agent.train_steps % agent.cfg.qnet.target_update_freq == 0:
        agent.target_net.load_state_dict(agent.q_net.state_dict())
    return loss.item()
