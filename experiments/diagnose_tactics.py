"""Why are tactical rule concepts learned poorly? Train three models on the same puzzle positions
and compare train and test AUC per label.

- local: a small network applied to each square separately (1x1 convolutions), then max and mean
  over squares. It can express the hanging-piece rule exactly, but nothing that needs neighbours.
- pooled: the residual CNN with only the max/mean summary (no flattened copy of the board).
- full: the residual CNN of the notebook (flattened copy plus max/mean).

Usage: python experiments/diagnose_tactics.py lichess_db_puzzle.csv.zst [N] [EPOCHS]
"""
import io
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import zstandard
from sklearn.metrics import roc_auc_score

from chesscoach.data import NUM_PLANES, RULE_LABELS, encode_board, iter_puzzles, rule_labels

torch.manual_seed(0)
path = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40_000
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
LABELS = ["hanging_piece:us", "hanging_piece:them", "pinned_piece:us", "pinned_piece:them",
          "fork:us", "fork:them", "trapped_piece:us", "trapped_piece:them",
          "isolated_pawn:us", "outpost:them"]
columns = [RULE_LABELS.index(name) for name in LABELS]

start = time.time()
with open(path, "rb") as fh:
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
    puzzles = list(iter_puzzles(text, limit=N))
X = np.stack([encode_board(p.board) for p in puzzles]).astype(np.float32)
X[:, 19:23] *= 0.1
X[:, 25:27] *= 0.1
Y = np.array([rule_labels(p.board) for p in puzzles], dtype=np.float32)[:, columns]
n_train = int(0.8 * N)
print(f"{N} positions encoded in {time.time() - start:.0f}s", flush=True)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
                                  nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class Net(nn.Module):
    def __init__(self, kind, width=64, blocks=6):
        super().__init__()
        self.kind = kind
        if kind == "local":
            self.trunk = nn.Sequential(nn.Conv2d(NUM_PLANES, width, 1), nn.ReLU(), nn.Conv2d(width, width, 1), nn.ReLU(),
                                       nn.Conv2d(width, width, 1), nn.ReLU())
        else:
            self.trunk = nn.Sequential(nn.Conv2d(NUM_PLANES, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                                       nn.ReLU(), *[Block(width) for _ in range(blocks)])
        flat = 256 if kind == "full" else 0
        if flat:
            self.flat = nn.Sequential(nn.Flatten(), nn.Linear(width * 64, flat), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(flat + 2 * width, 128), nn.ReLU(), nn.Linear(128, len(LABELS)))

    def forward(self, x):
        h = self.trunk(x)
        parts = [h.amax(dim=(2, 3)), h.mean(dim=(2, 3))]
        if self.kind == "full":
            parts.insert(0, self.flat(h))
        return self.head(torch.cat(parts, dim=1))


@torch.no_grad()
def predict(model, X):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i:i + 1024]))).numpy() for i in range(0, len(X), 1024)])


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.mean() < 1 else float("nan")


results = {}
for kind in ("local", "pooled", "full"):
    start = time.time()
    model = Net(kind)
    data = torch.utils.data.TensorDataset(torch.from_numpy(X[:n_train]), torch.from_numpy(Y[:n_train]))
    loader = torch.utils.data.DataLoader(data, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * len(loader))
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    s_train, s_test = predict(model, X[:10_000]), predict(model, X[n_train:])
    results[kind] = [(auc(Y[:10_000, j], s_train[:, j]), auc(Y[n_train:, j], s_test[:, j])) for j in range(len(LABELS))]
    print(f"{kind}: trained in {time.time() - start:.0f}s", flush=True)

print(f"\n{'label':22s} {'prev':>6s}" + "".join(f" {k + ' train':>13s} {k + ' test':>12s}" for k in results))
for j, name in enumerate(LABELS):
    print(f"{name:22s} {Y[n_train:, j].mean():6.3f}" + "".join(f" {results[k][j][0]:13.3f} {results[k][j][1]:12.3f}" for k in results))
