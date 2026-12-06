import torch

OPS = {
    "add": torch.add,
    "multiply": torch.mul,
    "power": torch.pow,
    "max": torch.maximum,
}

def tensor_op(x: torch.Tensor, y: torch.Tensor, op: str) -> torch.Tensor:
    return OPS.get(op, torch.matmul)(x, y)
