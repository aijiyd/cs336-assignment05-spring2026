from transformers import PreTrainedTokenizerBase
from pathlib import Path
import torch
import torch.nn.functional as F

template = Path("cs336_alignment/prompts/alpaca_sft.prompt").read_text(
    encoding="utf-8"
)

def response_log_prob(
    model: torch.nn.Module, 
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response: str, 
):
    prefix = template.format(instruction=prompt, response="")

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    response_ids = response_ids + [tokenizer.eos_token_id]

    input_ids = torch.tensor(
        [prefix_ids + response_ids],
        dtype=torch.long,
        device=next(model.parameters()).device,
    )

    logits = model(input_ids).logits

    all_log_probs = F.log_softmax(logits[:, :-1], dim=-1)
    labels = input_ids[:, 1:]

    token_log_probs = torch.gather(
        all_log_probs,
        dim=-1,
        index=labels.unsqueeze(-1),
    ).squeeze(-1)

    start = len(prefix_ids) - 1
    end = start + len(response_ids)

    return token_log_probs[0, start:end].sum()


