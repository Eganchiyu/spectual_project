import numpy as np
import torch


def compute_effective_rank(J_tensor):
    """
    计算雅可比矩阵的有效秩
    """
    if isinstance(J_tensor, torch.Tensor):
        J = J_tensor.detach().cpu().numpy()
    else:
        J = J_tensor

    # 计算奇异值
    S = np.linalg.svd(J, compute_uv=False)

    # 计算有效秩
    p = S / (S.sum() + 1e-12)
    eff_rank = np.exp(-np.sum(p * np.log(p + 1e-12)))

    return eff_rank, S


def compute_conv1_param_jacobian(model, inputs, device):
    """
    计算 conv1 参数雅可比矩阵
    J = d f(x) / d theta_conv1
    返回: 雅可比矩阵, 有效秩
    """
    model.eval()

    x = inputs[0:1].to(device)
    x.requires_grad_(False)

    outputs = model(x)  # (1, 10)
    num_outputs = outputs.shape[1]

    # 只取 conv1 参数
    params = []
    for name, p in model.named_parameters():
        if "conv1" in name:
            params.append(p)

    jacobian_rows = []

    for i in range(num_outputs):
        grads = torch.autograd.grad(
            outputs[0, i],
            params,
            retain_graph=True,
            create_graph=False
        )

        grad_flat = torch.cat([g.reshape(-1) for g in grads])
        jacobian_rows.append(grad_flat)

    J = torch.stack(jacobian_rows)  # (10, 416)

    # 计算有效秩
    eff_rank, _ = compute_effective_rank(J)

    return J.detach(), eff_rank