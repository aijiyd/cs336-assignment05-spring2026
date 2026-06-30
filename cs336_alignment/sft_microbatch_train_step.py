from cs336_alignment.masked_normalize import masked_normalize
import torch

def sft_microbatch_train_step(
    policy_log_probs,
    response_mask,
    gradient_accumulation_steps,
    normalize_constant=1.0,
):
    batch_size = policy_log_probs.shape[0]

    loss = masked_normalize(
        -policy_log_probs,
        response_mask,
        dim=None,
        normalize_constant=normalize_constant * batch_size * gradient_accumulation_steps,
    )

    loss.backward()

    return loss, {}