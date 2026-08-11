import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime


# 1. 模型定义 (示例 CNN)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)  # 被监测层
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 14 * 14, 64)
        self.fc2 = nn.Linear(64, 10)  # 被监测层

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 2. 初始化
model = SimpleCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()
history = {name: {"lambda_max": [], "rank": []} for name in MONITOR_LAYERS}

# 3. 训练循环
print(f"🚀 开始在 {DEVICE} 上训练...")
for epoch in range(EPOCHS):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

        # 每 100 步监测一次动力学指标
        if i % 100 == 0:
            info = SpectralTool.get_jacobian_info(model, images, DEVICE)
            for name in MONITOR_LAYERS:
                history[name]["lambda_max"].append(info[name]["lambda_max"])
                history[name]["rank"].append(info[name]["eff_rank"])

    print(f"Epoch [{epoch + 1}/{EPOCHS}] 完成监测")


# 4. 自动保存与绘图
def save_results(history):
    # 保存 CSV
    rows = []
    for name in MONITOR_LAYERS:
        for idx, (l, r) in enumerate(zip(history[name]["lambda_max"], history[name]["rank"])):
            rows.append({"layer": name, "iteration": idx, "lambda_max": l, "eff_rank": r})
    pd.DataFrame(rows).to_csv(f"{SAVE_BASE}/metrics.csv", index=False)

    # 绘制动力学曲线

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    for name in MONITOR_LAYERS:
        ax1.plot(history[name]["lambda_max"], label=f"{name}")
        ax2.plot(history[name]["rank"], label=f"{name}")

    ax1.axhline(y=1.0, color='r', linestyle='--', label='Isometry Boundary')
    ax1.set_title("Spectral Radius (Stability)")
    ax1.set_xlabel("Log Steps (x100)")
    ax1.legend()

    ax2.set_title("Effective Rank (Low-rankness)")
    ax2.set_xlabel("Log Steps (x100)")
    ax2.legend()

    plt.savefig(f"{SAVE_BASE}/dynamics_report.png", dpi=300)
    print(f"✅ 实验报告图已保存至: {SAVE_BASE}/dynamics_report.png")
    plt.show()


save_results(history)