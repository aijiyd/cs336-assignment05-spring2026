from typing import Literal
import torch

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    masked_loss = per_token_policy_gradient_loss * mask
    
    if loss_normalization == "sequence":
        per_sequence_loss = masked_loss.sum(dim=-1) / mask.sum(dim=-1)
        loss = per_sequence_loss.mean()
    elif loss_normalization == "constant":
        loss = masked_loss.sum() / torch.tensor(normalization_constant, dtype=torch.float32)
    return loss