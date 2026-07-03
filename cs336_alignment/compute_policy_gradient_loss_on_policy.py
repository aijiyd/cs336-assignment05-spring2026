from typing import Literal
import torch

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor, 
    policy_log_probs: torch.Tensor, 
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none", 
    old_log_probs: torch.Tensor | None = None, 
    cliprange: float | None = None, 
    response_mask: torch.Tensor | None = None, 
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if raw_rewards_or_advantages.ndim == 1:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(-1)
    
    if importance_reweighting_method == "noclip":
        if old_log_probs is None:
            raise ValueError("old_log_probs is required")
        ratio = torch.exp(policy_log_probs - old_log_probs)
        per_token_policy_gradient_loss = -raw_rewards_or_advantages * ratio
    elif importance_reweighting_method == "grpo":
        if old_log_probs is None:
            raise ValueError("old_log_probs is required")
        if cliprange is None:
            raise ValueError("cliprange is required")

        ratio = torch.exp(policy_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1 - cliprange, 1 + cliprange)
        clipped = (ratio < 1 - cliprange) | (ratio > 1 + cliprange)

        objective = torch.minimum(
            raw_rewards_or_advantages * ratio,
            raw_rewards_or_advantages * clipped_ratio,
        )
        per_token_policy_gradient_loss = -objective
    elif importance_reweighting_method == "gspo":
        if old_log_probs is None:
            raise ValueError("old_log_probs is required")
        if cliprange is None:
            raise ValueError("cliprange is required")
        if response_mask is None:
            raise ValueError("response_mask is required")

        log_ratio = policy_log_probs - old_log_probs
        seq_log_ratio = (log_ratio * response_mask).sum(dim=-1, keepdim=True) / response_mask.sum(dim=-1, keepdim=True)
        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1 - cliprange, 1 + cliprange)
        clipped = (seq_ratio < 1 - cliprange) | (seq_ratio > 1 + cliprange)

        objective = torch.minimum(
            raw_rewards_or_advantages * seq_ratio,
            raw_rewards_or_advantages * clipped_seq_ratio,
        )
        per_token_policy_gradient_loss = -objective.expand_as(policy_log_probs)
    else:
        per_token_policy_gradient_loss = -raw_rewards_or_advantages * policy_log_probs
    metadata = {}
    if importance_reweighting_method == "grpo":
        if response_mask is None:
            metadata["clip_fraction"] = clipped.float().mean()
        else:
            metadata["clip_fraction"] = (clipped.float() * response_mask).sum() / response_mask.sum()
    elif importance_reweighting_method == "gspo":
        metadata["clip_fraction"] = clipped.float().mean()
    return per_token_policy_gradient_loss, metadata
