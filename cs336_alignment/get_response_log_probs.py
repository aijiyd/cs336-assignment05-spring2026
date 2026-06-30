from transformers import PreTrainedModel
import torch

def get_response_log_probs(
    model: PreTrainedModel, 
    input_ids: torch.Tensor, 
    labels: torch.Tensor, 
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    outputs = model(input_ids) # batch seq_len vocab_size
    logits = outputs.logits
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        all_log_probs = torch.log_softmax(logits, dim=-1)
        all_probs = torch.softmax(logits, dim=-1)
        token_entropy = -(all_probs * all_log_probs).sum(dim=-1)
        return {
            "log_probs": probs,
            "token_entropy": token_entropy
        }
    else:
        return {
            "log_probs": probs
        }
