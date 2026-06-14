import os
import torch
import pandas as pd
import numpy as np

class SkeletonDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, seq_len=30, skip_frame=4):
        self.files = []
        self.labels = []

        self.seq_len = seq_len
        self.skip_frame = skip_frame

        # ===== 读取所有CSV =====
        for fname in os.listdir(root_dir):
            if fname.endswith(".csv"):
                path = os.path.join(root_dir, fname)
                self.files.append(path)

                # 🔥 从文件名解析 action 标签
                # subject001-action003-move005.csv
                action = int(fname.split("-")[1].replace("action", ""))
                self.labels.append(action - 1)  # 从0开始

    # =========================
    # 🔥 关键：适配TAK CSV
    # =========================
    def load_file(self, path):

        # TAK文件：前7行是说明
        df = pd.read_csv(path, skiprows=7, header=None)

        # ⚠️ 自动判断列数（防止不同版本CSV）
        if df.shape[1] < 5:
            raise ValueError(f"CSV列数异常: {path}")

        # =========================
        # 提取 XYZ（核心！）
        # =========================
        # 根据你描述：XYZ在中间列（通常是3~5列）
        xyz = df.iloc[:, 2:5].values  # X,Y,Z

        # 转float
        xyz = np.array(xyz, dtype=np.float32)

        return xyz

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        data = self.load_file(self.files[idx])
        label = self.labels[idx]

        # ===== 时间采样 =====
        data = data[::self.skip_frame]

        # ===== 长度统一 =====
        if len(data) < self.seq_len:
            pad = np.zeros((self.seq_len - len(data), 3))
            data = np.vstack((data, pad))
        else:
            data = data[:self.seq_len]

        # ===== [T,3] → [3,T] =====
        data = np.transpose(data, (1, 0))

        return torch.tensor(data, dtype=torch.float32), torch.tensor(label)