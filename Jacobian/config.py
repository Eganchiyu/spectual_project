from datetime import datetime
import os
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001

criterion = nn.CrossEntropyLoss()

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

# 日志目录
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
SAVE_DIR = os.path.join("jacobian_logs", timestamp)
os.makedirs(SAVE_DIR, exist_ok=True)