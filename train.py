import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from dataset import SkeletonDataset
from model import ActionModel

# =====================
# 1. 数据集划分
# =====================
dataset = SkeletonDataset("skeleton")

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

# =====================
# 2. 模型
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ActionModel(num_classes=8).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# =====================
# ⭐ Early Stopping 参数
# =====================
best_acc = 0.0
patience = 5
bad_epochs = 0
max_epochs = 20   # ❗ 从30降到20（已经足够）

# =====================
# 3. 训练
# =====================
for epoch in range(max_epochs):

    # ======== train ========
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        out = model(x)
        loss = criterion(out, y)

        optimizer.zero_grad()
        loss.backward()

        # ⭐ 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_loss += loss.item()

    # ======== eval ========
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:   # ⭐ 注意：这里必须用 test_loader
            x, y = x.to(device), y.to(device)

            out = model(x)
            preds = torch.argmax(out, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

    acc = correct / total

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, Acc: {acc:.4f}")

    # =====================
    # ⭐ Early Stopping 核心逻辑
    # =====================
    if acc > best_acc:
        best_acc = acc
        bad_epochs = 0

        # 保存最优模型
        torch.save(model.state_dict(), "best_model.pth")

    else:
        bad_epochs += 1

    if bad_epochs >= patience:
        print(f"Early stopping triggered at epoch {epoch+1}")
        break