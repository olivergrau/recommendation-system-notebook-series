import torch
from torch.utils.data import Dataset

class NeuMFDataset(Dataset):
    """
    Dataset for NeuMF training: (user, item, label) triples.
    Assumes NumPy arrays for inputs.
    """

    def __init__(self, user_input, item_input, labels):
        self.user_input = torch.from_numpy(user_input).long()
        self.item_input = torch.from_numpy(item_input).long()
        self.labels     = torch.from_numpy(labels).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "user":  self.user_input[idx],
            "item":  self.item_input[idx],
            "label": self.labels[idx]
        }
