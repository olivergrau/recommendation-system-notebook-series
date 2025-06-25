import numpy as np
import torch
from torch.utils.data import Dataset

class SASRecDataset(Dataset):
    def __init__(self, artifacts_dir, max_seq_len=50):
        # 1) Load item-level history
        user_ptr  = np.load(f"{artifacts_dir}/user_ptr.npy")    # shape [U+1]
        user_hist = np.load(f"{artifacts_dir}/user_hist.npy")   # shape [total_items]
        self.user_ptr = user_ptr
        self.user_hist = user_hist
        self.max_seq_len = max_seq_len

        # 2) Compute sample lengths per user
        item_counts = user_ptr[1:] - user_ptr[:-1]              # [U]
        sample_lengths = np.clip(item_counts - 1, 0, None)      # each user with L items → L-1 samples

        # 3) Build sample-level pointer array
        sample_ptr = np.zeros(len(item_counts) + 1, dtype=np.int64)
        sample_ptr[1:] = np.cumsum(sample_lengths, dtype=np.int64)

        self.sample_ptr   = sample_ptr                          # shape [U+1]
        self.sample_total = int(sample_ptr[-1])
        self.num_users    = len(item_counts)

    def __len__(self):
        return self.sample_total

    def __getitem__(self, idx):
        # 1) Find user based on sample_ptr
        user = np.searchsorted(self.sample_ptr, idx, side="right") - 1

        # 2) Position within that user's samples
        user_sample_start = self.sample_ptr[user]
        pos_idx = idx - user_sample_start + 1   # sequence predicts the item at this position

        # 3) Extract that user's full item history
        start_item = self.user_ptr[user]
        end_item   = self.user_ptr[user+1]
        items = self.user_hist[start_item:end_item]  # length = item_counts[user]

        # 4) Build the input sequence (items before pos_idx)
        seq = items[max(0, pos_idx - self.max_seq_len): pos_idx]
        target = items[pos_idx]                     # the true next item

        # 5) Left-pad sequence to fixed length (yes! Left-padding is used, see SASRec paper)
        pad_len = self.max_seq_len - len(seq)
        seq = [0]*pad_len + seq.tolist()

        return {
            "user_idx": user,
            "sequence": torch.tensor(seq, dtype=torch.long),
            "pos_item": torch.tensor(int(target), dtype=torch.long)
        }
