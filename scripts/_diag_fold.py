"""单折诊断：留出 T01，逐轮记录测试准确率，看微调是否欠拟合。"""
import os, sys, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../model")
import train as T

random.seed(42); np.random.seed(42); torch.manual_seed(42)
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "wear_images")
by_tool = T.scan_dataset(root)
held = "T01"
test = by_tool[held]
tr = [s for t in sorted(by_tool) if t != held for s in by_tool[t]]
print(f"train={len(tr)} test={len(test)}", flush=True)

tr_loader = DataLoader(T.WearDataset(tr, T.train_tf), batch_size=16, shuffle=True)
te_loader = DataLoader(T.WearDataset(test, T.eval_tf), batch_size=16)
model = T.build_resnet18(True)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
crit = nn.CrossEntropyLoss()

for ep in range(1, 26):
    model.train()
    for x, y in tr_loader:
        opt.zero_grad(); crit(model(x), y).backward(); opt.step()
    acc, _, _ = T.evaluate(model, te_loader, "cpu")
    print(f"epoch {ep:02d} test_acc={acc:.4f}", flush=True)
