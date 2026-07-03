from cs336_alignment.aggregate_loss_across_microbatch_sequence import aggregate_loss_across_microbatch
from cs336_alignment.compute_policy_gradient_loss_on_policy import compute_policy_gradient_loss
from cs336_alignment.compute_group_normalized_rewards_grpo import compute_group_normalized_rewards
from cs336_alignment.compute_rollout_rewards import compute_rollout_rewards
from cs336_alignment.get_response_log_probs import get_response_log_probs
from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output
from typing import Callable, Literal
from transformers import PreTrainedTokenizerBase
import torch


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    metadata = {}
    model_device = next(model.parameters()).device
    tokenize_output = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids = tokenize_output["input_ids"].to(model_device)
    labels = tokenize_output["labels"].to(model_device)
    response_mask = tokenize_output["response_mask"].to(model_device)

    raw_rewards, metadata1 = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, metadata2 = compute_group_normalized_rewards(raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer)
    advantages = advantages.to(model_device)
    if old_log_probs is not None:
        old_log_probs = old_log_probs.to(model_device)
    metadata.update(metadata1)
    metadata.update(metadata2)
    
    if len(input_ids) % gradient_accumulation_steps != 0:
        raise ValueError("rollout batch size must be divisible by gradient_accumulation_steps")

    batch_size = len(input_ids) // gradient_accumulation_steps
    optimizer.zero_grad()
    total_loss = torch.tensor(0.0, device=input_ids.device)
    entropy_sum = torch.tensor(0.0, device=input_ids.device)
    entropy_count = torch.tensor(0.0, device=input_ids.device)
    clip_fraction_sum = torch.tensor(0.0, device=input_ids.device)
    clip_fraction_count = 0
    for i in range(0, len(input_ids), batch_size):  
        inputs_batch = input_ids[i:i+batch_size]
        labels_batch = labels[i:i+batch_size]
        advantages_batch = advantages[i:i+batch_size]
        mask_batch = response_mask[i: i+batch_size]
        old_log_probs_batch = old_log_probs[i:i+batch_size] if old_log_probs is not None else None
        log_prob_output = get_response_log_probs(model, inputs_batch, labels_batch, return_token_entropy=True)
        log_probs = log_prob_output["log_probs"]
        token_entropy = log_prob_output["token_entropy"]
        entropy_sum += (token_entropy * mask_batch).sum().detach()
        entropy_count += mask_batch.sum().detach()
        per_token_policy_gradient_loss, metadata3 = compute_policy_gradient_loss(advantages_batch, log_probs, importance_reweighting_method, old_log_probs_batch, cliprange, mask_batch)
        loss_batch = aggregate_loss_across_microbatch(per_token_policy_gradient_loss, mask_batch, loss_normalization, normalization_constant)
        total_loss += loss_batch.detach()
        
        if loss_normalization == "sequence":
            loss_for_backward = loss_batch / gradient_accumulation_steps
        elif loss_normalization == "constant":
            loss_for_backward = loss_batch
        else:
            raise ValueError(f"Unknown loss_normalization: {loss_normalization}")

        loss_for_backward.backward()
        if "clip_fraction" in metadata3:
            clip_fraction_sum += metadata3["clip_fraction"].detach()
            clip_fraction_count += 1
        metadata.update({key: value for key, value in metadata3.items() if key != "clip_fraction"})
        
    if loss_normalization == "sequence":
        loss = total_loss / gradient_accumulation_steps
    elif loss_normalization == "constant":
        loss = total_loss
    else:
        raise ValueError(f"Unknown loss_normalization: {loss_normalization}")

    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        metadata["grad_norm"] = grad_norm
    if entropy_count.item() > 0:
        metadata["mean_token_entropy"] = entropy_sum / entropy_count
    if clip_fraction_count > 0:
        metadata["clip_fraction"] = clip_fraction_sum / clip_fraction_count
    optimizer.step()
    optimizer.zero_grad()
    return loss, metadata
