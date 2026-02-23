import numpy as np
import pandas as pd

import torch
import numpy as np
from torch.utils.data import Dataset

def scale(data):
    mu = np.mean(data)
    sigma = np.std(data)
    return (data - mu) / (sigma + 1e-7)

class NAB(Dataset):
    def __init__(self, data_dir, data_type, **options):
        self.data_dir = data_dir
        self.data_type = data_type
        self.options = options
        
        self.list_idx = []
        self.list_data = []
        self.len_data = 0
        self.dataset = self.build_data()

    def build_data(self):
        for idx_dir, dir in enumerate(self.data_dir):
            data = pd.read_csv(dir).value.to_numpy() # (4032,)

            data = scale(data)
            self.segment(data, idx_dir)

            data = data[:, np.newaxis] # (4032, 1)
            self.list_data.append(data)
            self.len_data += len(data)

        dataset = {
            "raw_data": np.concatenate(self.list_data, axis=0) # (20160, 1)
        }
        return dataset
    
    def segment(self, data, data_idx):
        if self.data_type == "Train":
            stride = self.options["stride_train"]
        else:
            stride = self.options["stride_eval"]

        for start_idx in range(0, len(data) - self.options["window"] + 1, stride):
            self.list_idx.append((data_idx, start_idx))

    def __len__(self):
        return len(self.list_idx)

    def __getitem__(self, idx):
        data_idx, start_idx = self.list_idx[idx]

        data_segment = self.list_data[data_idx][start_idx:start_idx + self.options["window"], :]
        return torch.tensor(data_segment, dtype=torch.float32)