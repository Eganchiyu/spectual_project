import torch.nn as nn
import torch.optim as optim
from config import *
import os
import pandas as pd  # 建议安装 pandas 方便保存数据
import matplotlib.pyplot as plt
from datetime import datetime
from spectrum_analyzer import SpectralTool
# 假设你的模型类叫 SimpleCNN
from model import SimpleCNN
model = SimpleCNN().to(DEVICE)

# # 这里仅作示例，请替换为你自己的模型
# model = nn.Sequential(
#     nn.Conv2d(1, 16, 3, name='conv1'), nn.ReLU(), nn.Flatten(),
#     nn.Linear(16 * 26 * 26, 10, name='fc2')
# ).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# 数据记录器
history = {name: {"lambda_max": [], "rank": []} for name in MONITOR_LAYERS}





# --- 在训练开始前创建保存目录 ---
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = f"experiment_results/{timestamp}"
os.makedirs(save_path, exist_ok=True)


def plot_and_save_dynamics(history):
    """
    不仅显示图像，还将其保存到磁盘
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 准备保存 CSV 的数据列表
    csv_data = []

    for name in MONITOR_LAYERS:
        # 1. 绘图
        ax1.plot(history[name]["lambda_max"], label=f"{name}")
        ax2.plot(history[name]["rank"], label=f"{name}")

        # 2. 整理数据用于保存
        # 将每个 iteration 的数据存入列表
        for i, (l_max, rk) in enumerate(zip(history[name]["lambda_max"], history[name]["rank"])):
            csv_data.append({
                "layer": name,
                "iteration": i * 100,  # 假设每 100 步监测一次
                "lambda_max": l_max,
                "effective_rank": rk
            })

    # 图表细节设置
    ax1.axhline(y=1.0, color='r', linestyle='--', label='Ideal Isometry')
    ax1.set_title("Stability: Jacobian Spectral Radius (Target ≈ 1)")
    ax1.set_xlabel("Steps (x100)")
    ax1.legend()

    ax2.set_title("Information Compression: Effective Rank")
    ax2.set_xlabel("Steps (x100)")
    ax2.legend()

    # --- 保存图像 ---
    img_file = os.path.join(save_path, "training_dynamics.jpg")
    plt.tight_layout()
    plt.savefig(img_file, dpi=300)  # 保存高分辨率图像
    print(f"✅ 图像已保存至: {img_file}")
    plt.show()

    # --- 保存原始数据 (CSV) ---
    df = pd.DataFrame(csv_data)
    csv_file = os.path.join(save_path, "metrics_data.csv")
    df.to_csv(csv_file, index=False)
    print(f"✅ 原始数据已保存至: {csv_file}")

if __name__ == "__main__":
    print("开始监控训练动力学...")
    for epoch in range(EPOCHS):
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # 正常训练
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # 每 100 步监测一次谱指标
            if i % 100 == 0:
                info = SpectralTool.get_jacobian_info(model, images, DEVICE)
                for name in MONITOR_LAYERS:
                    history[name]["lambda_max"].append(info[name]["lambda_max"])
                    history[name]["rank"].append(info[name]["eff_rank"])
                print(f"Epoch [{epoch}/{EPOCHS}] Step [{i}] - Monitoring...")
        # 在主循环最后调用
        plot_and_save_dynamics(history)