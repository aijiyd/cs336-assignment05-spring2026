from tests.conftest import input_ids
from transformers import PreTrainedTokenizerBase
import torch

def tokenize_prompt_and_output(
    prompt_strs: list[str], 
    output_strs: list[str], 
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    pad_token_id = tokenizer.pad_token_id

    full_ids = []
    input_ids = []
    labels = []
    response_mask = []
    for prompt, output in zip(prompt_strs, output_strs):
        prompt_id = tokenizer.encode(prompt, add_special_tokens=False)
        output_id = tokenizer.encode(output, add_special_tokens=False)
        full_id = prompt_id + output_id

        full_ids.append(full_id)
        response_mask.append([0] * (len(prompt_id) - 1) + [1] * len(output_id))
    
    max_len = max([len(ids) for ids in full_ids])
    for i in range(len(full_ids)):
        pad_len = max_len - len(full_ids[i])
        if pad_len > 0:
            full_ids[i] += [pad_token_id] * pad_len
            response_mask[i] += ([0] * pad_len)
        input_ids.append(full_ids[i][:-1])
        labels.append(full_ids[i][1:])
        
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "response_mask": torch.tensor(response_mask, dtype=torch.long),
    }



