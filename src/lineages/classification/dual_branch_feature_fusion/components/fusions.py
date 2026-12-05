import torch


def concatenate(left, right):
    return torch.cat((left.float(), right.float()), dim=-1)
