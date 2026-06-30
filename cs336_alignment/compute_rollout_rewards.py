import torch
from typing import Callable

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]], 
    rollout_responses: list[str], # rollout_batch_size = n_prompts_per_rollout_batch * group_size.
    repeated_ground_truths: list[str]
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = []
    format_rewards = []
    answer_rewards = []
    for response, truth in zip(rollout_responses, repeated_ground_truths):
        reward = reward_fn(response, truth)
        rewards.append(reward["reward"])
        format_rewards.append(reward["format_reward"])
        answer_rewards.append(reward["answer_reward"])
        
    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    metadata = {
        "mean_reward": sum(rewards) / len(rewards),
        "mean_format_reward": sum(format_rewards) / len(format_rewards),
        "mean_answer_reward": sum(answer_rewards) / len(answer_rewards),
    }
    return raw_rewards, metadata