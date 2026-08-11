import torch
import numpy as np


class SpectralTool:
    @staticmethod
    def get_jacobian_info(model, inputs, device):
        """
        在 GPU 上计算参数 Jacobian 的谱特征
        """
        model.eval()
        # 取单个样本进行敏感度分析
        x = inputs[0:1].detach().to(device)
        x.requires_grad_(True)
        outputs = model(x)

        results = {}
        for layer_name in MONITOR_LAYERS:
            # 获取该层的参数
            params = [p for n, p in model.named_parameters() if layer_name in n and p.requires_grad]
            if not params: continue

            jacobian_rows = []
            for i in range(outputs.shape[1]):
                # 计算输出对参数的梯度 (NTK 核心组件)
                grad = torch.autograd.grad(outputs[0, i], params,
                                           retain_graph=True, create_graph=False)
                # 必须 detach() 否则 GPU 显存不会释放
                jacobian_rows.append(torch.cat([g.detach().view(-1) for g in grad]))

            J = torch.stack(jacobian_rows)  # [类别数, 参数总数]
            G = J @ J.T  # 计算 Gram 矩阵，加速特征值提取

            # 使用 GPU 计算对称矩阵特征值
            eigvals = torch.linalg.eigvalsh(G)
            eigvals = torch.clamp(eigvals, min=0)

            # 指标 1: 谱半径 (稳定性，目标趋近 1)
            lambda_max = torch.sqrt(eigvals.max()).item()

            # 指标 2: 有效秩 (低秩化/信息压缩)
            prob = eigvals / (eigvals.sum() + 1e-10)
            ent = -torch.sum(prob * torch.log(prob + 1e-10))
            eff_rank = torch.exp(ent).item()

            results[layer_name] = {
                "lambda_max": lambda_max,
                "eff_rank": eff_rank
            }
            # 手动释放大张量
            del J, G, grad

        return results