import torch
import os
import torchvision
import torchvision.transforms as transforms

# 1. 硬件与路径配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_BASE = "/kaggle/working/results"
os.makedirs(SAVE_BASE, exist_ok=True)

# 2. 训练超参数
EPOCHS = 10
BATCH_SIZE = 128  # GPU 推荐使用较大的 Batch
LR = 0.01

# 3. 监测目标：必须与 model.py 中的变量名对应
MONITOR_LAYERS = ['conv1', 'fc2']

# 4. 数据加载
transform = transforms.ToTensor()
train_dataset = torchvision.datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)