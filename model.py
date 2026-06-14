import torch
import torch.nn as nn

class ActionModel(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        self.conv = nn.Conv1d(7, 64, kernel_size=3, padding=1)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.att = nn.Linear(256, 1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):

        # ⭐⭐⭐ 防 NaN（关键）
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

        x = self.conv(x)
        x = x.permute(0, 2, 1)

        x, _ = self.lstm(x)

        w = torch.softmax(self.att(x), dim=1)

        x = torch.sum(w * x, dim=1)

        return self.fc(x)