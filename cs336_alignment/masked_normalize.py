import torch

def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    masked_tensor = tensor * mask
    if dim is None:
        output = masked_tensor.sum() / normalize_constant
    else:
        output = masked_tensor.sum(dim=dim) / normalize_constant
    return output
