import torch
import torchvision
import torchvision.transforms as transforms

# 基础配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 64
LR = 0.01

# 数据加载 (FashionMNIST)
transform = transforms.ToTensor()
train_dataset = torchvision.datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# 需要监测的层名称（必须与你模型中的变量名一致）
MONITOR_LAYERS = ['conv1', 'fc2']