
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(202, 256)
        self.fc2 = nn.Linear(256, 256)
        self.pi = nn.Linear(256, 200)
        self.v = nn.Linear(256, 1)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.pi(h), self.v(h)

folder = Path(__file__).resolve().parent
data = np.load(folder / "weights.npz")

model = Net()

with torch.no_grad():
    model.fc1.weight.copy_(torch.tensor(data["W1"], dtype=torch.float32))
    model.fc1.bias.copy_(torch.tensor(data["b1"], dtype=torch.float32))

    model.fc2.weight.copy_(torch.tensor(data["W2"], dtype=torch.float32))
    model.fc2.bias.copy_(torch.tensor(data["b2"], dtype=torch.float32))

    model.pi.weight.copy_(torch.tensor(data["W3"], dtype=torch.float32))
    model.pi.bias.copy_(torch.tensor(data["b3"], dtype=torch.float32))

    model.v.weight.copy_(torch.tensor(data["W4"], dtype=torch.float32))
    model.v.bias.copy_(torch.tensor(data["b4"], dtype=torch.float32))

torch.save(model.state_dict(), folder / "weights.pth")

print("Hotovo! Váhy byly převedeny do weights.pth")
