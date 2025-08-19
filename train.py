from methods import *
from data import generate_data
import torch

seq_len = 128
d = 64

# MLP Parameters
lr = 0.01
iters = 1000
c = 1

results = torch.zeros(seq_len, seq_len)

keys, values = generate_data(seq_len, d, distribution="lowrank")

mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
optimizer = torch.optim.SGD(mlp.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iters)

for t in range(1, seq_len + 1):

    for _ in range(iters):
        mlp.zero_grad()
        v_pred = mlp(keys[t - c : t])
        loss = torch.norm(v_pred - values[t - c : t], dim=1).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

    results[t] = torch.norm(mlp(keys) - values, dim=1)

torch.save("loss.pt", loss)
