import torch
import torch.nn as nn

class ActionModel(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        self.conv = nn.Conv1d(3, 64, kernel_size=3, padding=1)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv(x)       # [B,64,T]
        x = x.permute(0, 2, 1)

        x, _ = self.lstm(x)
        x = x[:, -1, :]

        return self.fc(x)