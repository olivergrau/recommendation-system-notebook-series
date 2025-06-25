import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

class SASRecEvalDataset(Dataset):
    def __init__(self, test_data):
        """
        Wraps a list of test entries into a Dataset.
        Each entry is a dict with keys: 'user_idx', 'sequence', 'pos_item'.
        """
        self.test_data = test_data

    def __len__(self):
        return len(self.test_data)

    def __getitem__(self, idx):
        entry = self.test_data[idx]
        
        return entry["sequence"], entry["pos_item"]

class SASRecEvaluator:
    def __init__(
        self,
        model: torch.nn.Module,
        test_data: list,
        k: int = 10,
        batch_size: int = 128,
        num_workers: int = 8,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Batched evaluator for SASRec with in-batch negatives.
        """
        self.model = model.to(device)        
        self.k = k
        self.device = device

        ds = SASRecEvalDataset(test_data)
        self.loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=self._collate_fn
        )

    def _collate_fn(self, batch):
        # batch: list of (sequence_list, pos_item)
        seqs, pos_items = zip(*batch)
        lengths = [len(s) for s in seqs]
        max_len = max(lengths)
        B = len(seqs)

        # Pad sequences to max length in batch
        seq_tensor = torch.zeros((B, max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            seq_tensor[i, -len(s):] = torch.tensor(s, dtype=torch.long)

        pos_tensor = torch.tensor(pos_items, dtype=torch.long)
        return seq_tensor, pos_tensor

    def evaluate(self, all_item_embeddings: torch.Tensor):
        recalls, ndcgs = [], []
        self.model.eval()

        with torch.no_grad():
            for seq_batch, pos_batch in tqdm(self.loader, desc="🔍 Evaluating"):
                seq_batch = seq_batch.to(self.device)
                pos_batch = pos_batch.to(self.device)

                # 1) Obtain user sequence embeddings
                user_embs = self.model(seq_batch)                       # [B, d]

                # 2) Score against all item embeddings
                scores = user_embs @ all_item_embeddings.T         # [B, num_items]

                # 3) Find top-k items per user
                topk = torch.topk(scores, k=self.k, dim=1).indices      # [B, k]

                # 4) Compute Recall@k
                mask = (topk == pos_batch.unsqueeze(1))
                recall_batch = mask.any(dim=1).float().cpu().numpy()    # [B]

                # 5) Compute NDCG@k
                # For each row, find the rank of the true item (or k if missing)
                rank = torch.where(
                    mask,
                    torch.arange(self.k, device=self.device).unsqueeze(0),
                    torch.full_like(mask, self.k, dtype=torch.long)
                ).min(dim=1).values                                          
                ndcg_batch = (rank < self.k).float() * (1.0 / torch.log2(rank.float() + 2.0))
                ndcg_batch = ndcg_batch.cpu().numpy()                     # [B]

                recalls.append(recall_batch)
                ndcgs.append(ndcg_batch)

        recall = np.concatenate(recalls).mean()
        ndcg   = np.concatenate(ndcgs).mean()
        
        return {f"Recall@{self.k}": recall, f"NDCG@{self.k}": ndcg}
