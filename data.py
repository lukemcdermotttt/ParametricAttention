import torch


def generate_data(seq_len, d, distribution="lowrank"):
    keys = torch.randn(seq_len, d)
    keys = keys / torch.norm(keys, dim=1, keepdim=True)

    if distribution == "lowrank":
        W1 = torch.randn(d, d // 2)
        W2 = torch.randn(d // 2, d)
        values = keys @ W1 @ W2

    return keys, values
