import torch
from torch import nn

class TrainGuard(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(8, 128, 3, padding=1), nn.GELU())
        self.gru = nn.GRU(128, 384, num_layers=2, batch_first=True)
        self.head = nn.Linear(384, 5)

    def forward(self, x):
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.gru(x)
        return self.head(x[:, -1])
