import matplotlib.pyplot as plt
import numpy as np
import os


def plot_effective_rank_curve(eff_rank_history, acc_history, save_dir):
    """
    绘制有效秩和准确率随epoch的变化曲线
    """
    epochs = range(1, len(eff_rank_history) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # 有效秩曲线
    color = 'tab:blue'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Effective Rank', color=color)
    ax1.plot(epochs, eff_rank_history, 'o-', color=color, label='Effective Rank')
    ax1.tick_params(axis='y', labelcolor=color)

    # 准确率曲线
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Test Accuracy', color=color)
    ax2.plot(epochs, acc_history, 's-', color=color, label='Test Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Jacobian Effective Rank vs Test Accuracy')
    fig.tight_layout()
    plt.savefig(os.path.join(save_dir, 'effrank_vs_acc.png'))
    plt.close()


def plot_singular_values(singular_values_history, save_dir):
    """
    绘制奇异值分布随epoch的变化
    """
    plt.figure(figsize=(10, 6))

    for epoch, sv in enumerate(singular_values_history, 1):
        plt.semilogy(sv, 'o-', alpha=0.7, label=f'Epoch {epoch}')

    plt.xlabel('Singular Value Index')
    plt.ylabel('Singular Value (log scale)')
    plt.title('Evolution of Singular Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'singular_values_evolution.png'))
    plt.close()


def plot_conv1_kernel_importance(J, epoch, save_dir):
    """
    将参数 Jacobian reshape 成 (10,16,5,5)
    并计算每个类别对每个卷积核的 Frobenius norm
    输出 10x16 热图
    """
    J_np = J.cpu().numpy()

    # 去掉 bias（如果存在）
    weight_dim = 16 * 1 * 5 * 5
    J_weight = J_np[:, :weight_dim]

    # reshape
    J_weight = J_weight.reshape(10, 16, 5, 5)

    # 计算 Frobenius norm
    importance = np.linalg.norm(J_weight, axis=(2, 3))  # (10,16)

    plt.figure(figsize=(12, 6))
    plt.imshow(importance, aspect="auto", cmap="viridis")
    plt.colorbar(label="Kernel Sensitivity (Fro Norm)")
    plt.title(f"Conv1 Kernel Importance (Epoch {epoch})")
    plt.xlabel("Kernel Index")
    plt.ylabel("Class Index")

    # 添加数值标注
    for i in range(importance.shape[0]):
        for j in range(importance.shape[1]):
            plt.text(j, i, f'{importance[i, j]:.1f}',
                     ha='center', va='center', color='white', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"kernel_importance_epoch{epoch:02d}.png"))
    plt.close()


def plot_conv1_kernel_maps(J, epoch, save_dir, class_idx=0):
    """
    可视化某个类别对 16 个卷积核的梯度 (5x5)
    """
    J_np = J.cpu().numpy()
    weight_dim = 16 * 1 * 5 * 5
    J_weight = J_np[:, :weight_dim]
    J_weight = J_weight.reshape(10, 16, 5, 5)

    kernels = J_weight[class_idx]  # (16,5,5)

    vmax = np.max(np.abs(kernels))
    vmin = -vmax

    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    fig.suptitle(f'Class {class_idx} Conv1 Gradient Maps (Epoch {epoch})', fontsize=16)

    for i, ax in enumerate(axes.flat):
        im = ax.imshow(
            kernels[i],
            cmap="RdBu",
            vmin=vmin,
            vmax=vmax
        )
        ax.set_title(f"Kernel {i}")
        ax.axis("off")

    plt.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"class{class_idx}_kernel_maps_epoch{epoch:02d}.png"))
    plt.close()