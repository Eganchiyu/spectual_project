import torch
import numpy as np
from config import *


class SpectralTool:
    @staticmethod
    def get_jacobian_info(model, inputs, device):
        """
        计算参数 Jacobian 的谱信息: J = d(Outputs) / d(Params)
        """
        model.eval()
        # 取一个 batch 中的第一个样本作为代表进行分析
        x = inputs[0:1].to(device)
        x.requires_grad_(True)
        outputs = model(x)

        results = {}
        for layer_name in MONITOR_LAYERS:
            # 动态获取模型层参数
            params = [p for n, p in model.named_parameters() if layer_name in n and p.requires_grad]
            if not params: continue

            # 计算参数 Jacobian (每一个输出类别对该层所有参数的导数)
            jacobian_rows = []
            for i in range(outputs.shape[1]):
                grad = torch.autograd.grad(outputs[0, i], params,
                                           retain_graph=True, create_graph=False)
                # 将该层所有参数导数拉平连接
                jacobian_rows.append(torch.cat([g.detach().view(-1) for g in grad]))

            J = torch.stack(jacobian_rows)  # 形状: [类别数10, 参数总数]

            # 计算 Gram 矩阵 G = J @ J.T (10x10, 计算极快)
            # 根据 RMT，G 的特征值即为 J 的奇异值的平方
            G = J @ J.T
            eigvals = torch.linalg.eigvalsh(G)
            eigvals = torch.clamp(eigvals, min=0)  # 保证非负

            # 1. 稳定性指标：谱半径 (最大特征值的开方，对应奇异值)
            lambda_max = torch.sqrt(eigvals.max()).item()

            # 2. 低秩化指标：有效秩 (基于特征值分布的熵)
            prob = eigvals / (eigvals.sum() + 1e-10)
            ent = -torch.sum(prob * torch.log(prob + 1e-10))
            eff_rank = torch.exp(ent).item()

            results[layer_name] = {
                "lambda_max": lambda_max,
                "eff_rank": eff_rank,
                "eigvals": eigvals.cpu().numpy()
            }
        return results