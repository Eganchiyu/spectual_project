from model import SimpleCNN
from trainer import Trainer
import config
import torch.optim as optim

def main():
    model = SimpleCNN().to(config.DEVICE)

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-08
    )
    trainer = Trainer(model, optimizer, config)
    trainer.fit()

if __name__ == "__main__":
    main()