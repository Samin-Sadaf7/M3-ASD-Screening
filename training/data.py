from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class M3Dataset(Dataset):
    def __init__(self, root, indices):
        root = Path(root)
        self.video = np.load(root / "video_features.npy").astype("float32")
        self.tab = np.load(root / "tabular_features.npy").astype("float32")
        self.meta = pd.read_csv(root / "metadata.csv")
        self.indices = np.asarray(indices)
        if len(self.video) != len(self.tab) or len(self.tab) != len(self.meta):
            raise ValueError("video, tabular, and metadata row counts must match")
        if "label" not in self.meta or "note" not in self.meta:
            raise ValueError("metadata.csv must contain label and note columns")
        self.mean = self.tab[self.indices].mean(0)
        self.std = self.tab[self.indices].std(0) + 1e-6
        self.tab = (self.tab - self.mean) / self.std
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        j = int(self.indices[i])
        return (torch.from_numpy(self.video[j]), torch.from_numpy(self.tab[j]),
                str(self.meta.iloc[j]["note"]), torch.tensor(int(self.meta.iloc[j]["label"])))
