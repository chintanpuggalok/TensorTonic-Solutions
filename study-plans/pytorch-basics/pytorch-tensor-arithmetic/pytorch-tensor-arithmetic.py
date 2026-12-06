import torch

def tensor_op(x: torch.Tensor, y: torch.Tensor, op: str) -> torch.Tensor:
    if op == "add":
        return torch.add(x, y)
    if op == "multiply":
        return torch.mul(x, y)
    if op == "power":
        return torch.pow(x, y)
    if op == "max":
        return torch.maximum(x, y)
    if op == "matmul":
        return torch.mm(x, y)  # Use x @ y if vectors or batches are allowed.
    raise ValueError(f"Unsupported operation: {op}")