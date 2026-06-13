import torch
import numpy as np
from torch.utils.data import Dataset

class AugmentedDataset(Dataset):
    def __init__(self, x, rets, stock_ids, dates, augment=False, mixup_alpha=0.2):
        self.x = x
        self.rets = rets
        self.stock_ids = np.array(stock_ids)
        self.dates = np.array(dates)
        self.augment = augment
        self.mixup_alpha = mixup_alpha

    def __len__(self): return len(self.x)

    def __getitem__(self, idx):
        x = self.x[idx].clone()
        y_reg = self.rets[idx]
        date_int = self.dates[idx]
        s_id = self.stock_ids[idx]

        if self.augment:
            if np.random.rand() < 0.5:
                x = x + torch.randn_like(x) * 0.005 
        return x, torch.tensor(y_reg, dtype=torch.float32), date_int, s_id