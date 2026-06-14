import torch

def accuracy(pred, y):
    _, p = torch.max(pred, 1)
    return (p == y).sum().item() / y.size(0)