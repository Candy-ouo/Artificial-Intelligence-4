import os
import torch
import pandas as pd
import numpy as np

class SkeletonDataset(torch.utils.data.Dataset):

    def __init__(self, root_dir, seq_len=200, skip=2):
        self.files = []
        self.labels = []
        self.seq_len = seq_len
        self.skip = skip

        for f in os.listdir(root_dir):
            if f.endswith(".csv"):
                self.files.append(os.path.join(root_dir, f))

                action = int(f.split("-")[1].replace("action", ""))
                self.labels.append(action - 1)

    def load_file(self, path):
        df = pd.read_csv(path, skiprows=7)

        # 只保留数值列
        df = df.select_dtypes(include=['number'])

        # ⭐⭐⭐关键修复1：清理 NaN / Inf
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)

        return df.values.astype(np.float32)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        data = self.load_file(self.files[idx])
        label = self.labels[idx]

        # ========= 1. 时间采样 =========
        data = data[::self.skip]

        # ========= 2. 固定时间长度 =========
        T = self.seq_len
        if len(data) < T:
            pad = np.zeros((T - len(data), data.shape[1]))
            data = np.vstack([data, pad])
        else:
            data = data[:T]

        # ========= 3. 关节数 =========
        joint_dim = 7
        V = data.shape[1] // joint_dim

        V = min(V, 80)   # 防86/87问题

        data = data[:, :V * joint_dim]
        data = data.reshape(T, V, joint_dim)

        # ========= 4. Position + Rotation =========
        rot = data[:, :, 0:4]
        pos = data[:, :, 4:7]

        feat = np.concatenate([rot, pos], axis=2)

        # ⭐⭐⭐关键修复2：防止数值爆炸
        feat = np.clip(feat, -10, 10)

        feat = np.transpose(feat, (2, 0, 1))  # [7,T,V]

        # ⭐⭐⭐关键修复3：压缩V（避免模型不稳定）
        feat = feat.reshape(7, T * V) # [7,T]

        return torch.tensor(feat, dtype=torch.float32), torch.tensor(label)