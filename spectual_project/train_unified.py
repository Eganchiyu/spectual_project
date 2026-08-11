"""
统一训练管线：一个模型，同时启用谱分析与 Jacobian 两组实验埋点。
- 谱分析埋点（每 100 步）：权重/激活 Gram 谱的谱半径与有效秩，来自 spectrum_analyzer.SpectralTool
- Jacobian 埋点（每轮）：conv1 参数->输出雅可比矩阵的有效秩、核重要性、核图，来自 jacobian.spectrum / jacobian.plotting
所有结果统一保存到 experiment_results/<时间戳>/
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from datetime import datetime

from model import SimpleCNN
from spectrum_analyzer import SpectralTool
from jacobian.spectrum import compute_conv1_param_jacobian
from jacobian.plotting import (
    plot_conv1_kernel_importance,
    plot_conv1_kernel_maps,
    plot_effective_rank_curve,
    plot_singular_values,
)

# ---------- 配置 ----------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001
MONITOR_LAYERS = ["conv1", "fc2"]

transform = transforms.ToTensor()
train_dataset = torchvision.datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.FashionMNIST(
    root="./data", train=False, download=True, transform=transform
)
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=1000, shuffle=False
)

# 结果目录
save_dir = os.path.join("experiment_results", datetime.now().strftime("%Y%m%d_%H%M%S"))
os.makedirs(save_dir, exist_ok=True)

model = SimpleCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# 埋点记录器
spec_history = {name: {"lambda_max": [], "rank": []} for name in MONITOR_LAYERS}
jac_eff_rank_history = []
jac_acc_history = []
jac_singular_history = []
fixed_x = None


def train_one_epoch():
    """训练一轮；每 100 步做谱分析埋点"""
    model.train()
    total_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if i % 100 == 0:
            info = SpectralTool.get_jacobian_info(model, images, DEVICE)
            for name in MONITOR_LAYERS:
                spec_history[name]["lambda_max"].append(info[name]["lambda_max"])
                spec_history[name]["rank"].append(info[name]["eff_rank"])

    return total_loss / len(train_loader)


def evaluate():
    """测试准确率"""
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            preds = torch.argmax(model(images), dim=1)
            correct += (preds == labels).sum().item()
    return correct / len(test_dataset)


def analyze_jacobian(epoch):
    """每轮做 Jacobian 埋点：conv1 参数雅可比的有效秩、核重要性、核图"""
    global fixed_x
    if fixed_x is None:
        fixed_x = next(iter(train_loader))[0][0:1]

    J, eff_rank = compute_conv1_param_jacobian(model, fixed_x, DEVICE)
    S = np.linalg.svd(J.detach().cpu().numpy(), compute_uv=False)

    jac_eff_rank_history.append(eff_rank)
    jac_singular_history.append(S)

    plot_conv1_kernel_importance(J, epoch, save_dir)
    plot_conv1_kernel_maps(J, epoch, save_dir, class_idx=0)
    return eff_rank


def save_spectral_results():
    """谱分析汇总：动力学曲线 + 原始数据 CSV"""
    csv_data = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name in MONITOR_LAYERS:
        ax1.plot(spec_history[name]["lambda_max"], label=name)
        ax2.plot(spec_history[name]["rank"], label=name)
        for i, (l, r) in enumerate(
            zip(spec_history[name]["lambda_max"], spec_history[name]["rank"])
        ):
            csv_data.append({
                "layer": name,
                "iteration": i * 100,
                "lambda_max": l,
                "effective_rank": r,
            })

    ax1.axhline(y=1.0, color="r", linestyle="--", label="Ideal Isometry")
    ax1.set_title("Stability: Jacobian Spectral Radius (Target \u2248 1)")
    ax1.set_xlabel("Steps (x100)")
    ax1.legend()

    ax2.set_title("Information Compression: Effective Rank")
    ax2.set_xlabel("Steps (x100)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "training_dynamics.jpg"), dpi=300)
    plt.close(fig)

    pd.DataFrame(csv_data).to_csv(os.path.join(save_dir, "metrics_data.csv"), index=False)


def main():
    print(f"统一管线 | 设备: {DEVICE} | Epochs: {EPOCHS} | 结果目录: {save_dir}")

    for epoch in range(EPOCHS):
        loss = train_one_epoch()
        acc = evaluate()
        jac_acc_history.append(acc)
        eff_rank = analyze_jacobian(epoch)
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | Loss: {loss:.4f} | "
            f"Acc: {acc:.4f} | Jacobian EffRank: {eff_rank:.4f}"
        )

    save_spectral_results()
    plot_effective_rank_curve(jac_eff_rank_history, jac_acc_history, save_dir)
    plot_singular_values(jac_singular_history, save_dir)
    print(f"全部结果已保存至: {save_dir}")


if __name__ == "__main__":
    main()
