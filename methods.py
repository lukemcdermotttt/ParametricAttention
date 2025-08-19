import math
import torch.nn as nn
import torch


def attention(queries, keys, values):
    exp_qk = torch.exp(queries @ keys.T / 2 ** (0.5))
    exp_qk = exp_qk / torch.sum(exp_qk, dim=1, keepdims=True)
    output = exp_qk @ values
    return output


def linear_attention(queries, keys, values):
    qk = queries @ keys.T
    qk = qk / torch.sum(qk, dim=1, keepdims=True)
    output = qk @ values
    return output


def unnormalized_linear_attention(queries, keys, values):
    return queries @ keys.T @ values


def hardmax_attention(queries, keys, values):
    exp_qk = 10 ** (queries @ keys.T / 2 ** (0.5))
    exp_qk = exp_qk / torch.sum(exp_qk, dim=1, keepdims=True)
    output = exp_qk @ values
    return output


def parametric_attention(
    queries, keys, values, activation=nn.ReLU(), lr=0.01, iters=1000
):
    mlp = nn.Sequential(nn.Linear(2, 4), activation, nn.Linear(4, 2))

    optimizer = torch.optim.SGD(mlp.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iters)
    for _ in range(iters):
        mlp.zero_grad()
        v_pred = mlp(keys)
        loss = torch.sum((v_pred - values) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()

    return mlp(queries).detach().cpu()


def deep_attention(queries, keys, values, activation=nn.ReLU(), lr=0.01, iters=100):
    mlp = nn.Sequential(nn.Linear(len(keys), 4), activation, nn.Linear(4, 2))

    optimizer = torch.optim.SGD(mlp.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iters)

    for _ in range(iters):
        mlp.zero_grad()
        v_pred = mlp(torch.exp(keys @ keys.T))
        loss = torch.sum((v_pred - values) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()

    return mlp(torch.exp(queries @ keys.T)).detach().cpu()


def hybrid_attention(queries, keys, values, lr=0.01, iters=1000, num_tokens=1):
    trainable_keys = nn.Parameter(torch.randn((num_tokens, keys.size(-1))))
    trainable_values = nn.Parameter(torch.randn((num_tokens, values.size(-1))))

    optimizer = torch.optim.SGD([trainable_keys, trainable_values], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iters)

    keys = torch.cat([trainable_keys, keys], dim=0)
    values = torch.cat([trainable_values, values], dim=0)
    for _ in range(iters):
        optimizer.zero_grad()
        v_pred = attention(keys, keys, values)
        loss = torch.sum((v_pred - values) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()

    return attention(queries, keys, values).detach().cpu()
