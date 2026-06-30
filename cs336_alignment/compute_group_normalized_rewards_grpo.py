from typing import Literal
import torch

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int, 
    baseline: Literal["mean", "none"] = "mean", 
    advantage_eps: float = 1e-6, 
    advantage_normalizer: Literal["std", "none", "mean"] = "std"
):
    grouped_rewards = raw_rewards.reshape(-1, group_size)
    std = grouped_rewards.std(-1, keepdim=True)
    mean_rewards = torch.mean(grouped_rewards, -1, keepdim=True)
    
    if baseline == "mean":
        advantages = grouped_rewards - mean_rewards
    else:
        advantages = grouped_rewards

    if advantage_normalizer == "std":
        advantages /= (std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages /= (mean_rewards + advantage_eps)

    advantages = advantages.reshape(-1)

    metadata = {
        "mean_rewards": mean_rewards,
        "max_rewards": grouped_rewards.max(-1, keepdim=True),
        "min_rewards": grouped_rewards.min(-1, keepdim=True)
    }
    return advantages, metadata
