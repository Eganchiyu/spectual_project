from spectrum import compute_conv1_param_jacobian
from plotting import *
import torch
import os


class Trainer:
    def __init__(self, model, optimizer, config):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.fixed_x = None

        # 记录历史数据
        self.eff_rank_history = []
        self.acc_history = []
        self.singular_values_history = []

    def train_one_epoch(self):
        """单轮训练"""
        self.model.train()
        total_loss = 0

        for images, labels in self.config.train_loader:
            images = images.to(self.config.DEVICE)
            labels = labels.to(self.config.DEVICE)

            self.optimizer.zero_grad()
            loss = self.config.criterion(self.model(images), labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.config.train_loader)

    def evaluate(self):
        """测试模型准确率"""
        self.model.eval()
        correct = 0

        with torch.no_grad():
            for images, labels in self.config.test_loader:
                images = images.to(self.config.DEVICE)
                labels = labels.to(self.config.DEVICE)

                outputs = self.model(images)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()

        return correct / len(self.config.test_dataset)

    def analyze_jacobian(self, epoch):
        """
        分析雅可比矩阵：计算有效秩并生成可视化
        """
        # 固定一个样本用于分析
        if self.fixed_x is None:
            self.fixed_x = next(iter(self.config.train_loader))[0][0:1]

        # 计算雅可比矩阵和有效秩
        J, eff_rank = compute_conv1_param_jacobian(
            self.model,
            self.fixed_x,
            self.config.DEVICE
        )

        # 计算奇异值用于可视化
        _, S = compute_effective_rank_internal(J)

        print(f"Epoch {epoch:2d} | Effective Rank: {eff_rank:.4f}")

        # 记录历史
        self.eff_rank_history.append(eff_rank)
        self.singular_values_history.append(S)

        # 生成可视化
        plot_conv1_kernel_importance(J, epoch, self.config.SAVE_DIR)
        plot_conv1_kernel_maps(J, epoch, self.config.SAVE_DIR, class_idx=0)

        return eff_rank

    def fit(self):
        """训练主循环"""
        print("=" * 50)
        print("Starting Training with Jacobian Analysis")
        print("=" * 50)

        # 初始分析
        print("\nEpoch 0 (Initial):")
        self.analyze_jacobian(0)
        initial_acc = self.evaluate()
        self.acc_history.append(initial_acc)
        print(f"Initial Test Accuracy: {initial_acc:.4f}")

        # 正式训练
        for epoch in range(1, self.config.EPOCHS + 1):
            print(f"\n{'=' * 40}")
            print(f"Epoch {epoch}/{self.config.EPOCHS}")

            # 训练
            loss = self.train_one_epoch()

            # 测试
            test_accuracy = self.evaluate()
            self.acc_history.append(test_accuracy)

            # 雅可比分析
            eff_rank = self.analyze_jacobian(epoch)

            print(f"Loss: {loss:.4f} | Test Acc: {test_accuracy:.4f}")

        # 训练结束，绘制汇总图
        print("\n" + "=" * 50)
        print("Training completed. Generating final plots...")

        plot_effective_rank_curve(
            self.eff_rank_history,
            self.acc_history,
            self.config.SAVE_DIR
        )

        plot_singular_values(
            self.singular_values_history,
            self.config.SAVE_DIR
        )

        print(f"All results saved to: {self.config.SAVE_DIR}")


# 辅助函数
def compute_effective_rank_internal(J_tensor):
    """内部使用的有效秩计算函数"""
    if isinstance(J_tensor, torch.Tensor):
        J = J_tensor.detach().cpu().numpy()
    else:
        J = J_tensor

    S = np.linalg.svd(J, compute_uv=False)
    p = S / (S.sum() + 1e-12)
    eff_rank = np.exp(-np.sum(p * np.log(p + 1e-12)))

    return eff_rank, S