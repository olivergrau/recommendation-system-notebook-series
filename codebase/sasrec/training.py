# sasrec_trainer.py

from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from codebase.sasrec.evaluator import SASRecEvaluator  # adjust import as needed

@dataclass
class SASRecTrainerConfig:
    num_epochs: int = 10
    learning_rate: float = 1e-3
    batch_size: int = 128
    num_workers_train: int = 4
    pin_memory: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    k: int = 10                                  # top-K for validation
    patience: int = 3                            # epochs to wait for improvement
    min_delta: float = 1e-4                      # minimal change to count as improvement
    validate_every: int = 1                      # run validation every N epochs
    validation_metric: str = "Recall@10"         # which metric to monitor
    model_save_path: str = "artifacts/sasrec/sasrec_model.pt"

class SASRecTrainer:
    def __init__(self,
                 model: torch.nn.Module,
                 train_dataset,
                 test_data: list,
                 config: SASRecTrainerConfig):
        """
        Trainer for SASRec with in-batch negatives and early stopping.
        """
        self.cfg = config
        self.device = config.device
        self.model = model.to(self.device)

        # DataLoader for training, with collate_fn that matches your dataset
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            pin_memory=config.pin_memory,
            num_workers=config.num_workers_train,
            collate_fn=self._collate_fn  # <-- important!
        )

        # Evaluator for validation
        self.evaluator = SASRecEvaluator(
            model             = self.model,
            test_data         = test_data,
            k                 = config.k,
            batch_size        = config.batch_size,
            num_workers       = config.num_workers_train,
            device            = self.device
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate
        )

    def _collate_fn(self, batch):
        """
        batch is a list of dicts from SASRecDataset:
          { "user_idx": int,
            "sequence": LongTensor[L],
            "pos_item": LongTensor[1] }
        We stack them into batched tensors.
        """
        user_idxs = torch.tensor([b["user_idx"] for b in batch], dtype=torch.long)
        sequences = torch.stack([b["sequence"] for b in batch], dim=0)  # [B, L]
        pos_items = torch.stack([b["pos_item"] for b in batch], dim=0)  # [B]

        return {
            "user_idx": user_idxs,
            "sequence": sequences,
            "pos_item": pos_items
        }

    def train(self):
        print(f"🚀 Training on {self.device} for {self.cfg.num_epochs} epochs")
        best_score = -float("inf")
        epochs_no_improve = 0

        for epoch in range(1, self.cfg.num_epochs + 1):
            self.model.train()
            total_loss = 0.0

            for batch in tqdm(self.train_loader,
                              desc=f"Epoch {epoch}/{self.cfg.num_epochs}"):
                seqs    = batch["sequence"].to(self.device)   # [B, L]
                targets = batch["pos_item"].to(self.device)   # [B]

                self.optimizer.zero_grad()
                user_vecs = self.model(seqs)                  # [B, D]
                item_vecs = self.model.item_embedding(targets)  # [B, D]

                # In-batch softmax loss
                logits = torch.matmul(user_vecs, item_vecs.T) # [B, B]
                labels = torch.arange(logits.size(0), device=self.device)
                loss = F.cross_entropy(logits, labels)

                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(self.train_loader)
            print(f"📉 Epoch {epoch} | Avg Training Loss: {avg_loss:.4f}")

            # Validation and early stopping
            if epoch % self.cfg.validate_every == 0:
                metrics   = self.evaluator.evaluate(self.model.item_embedding.weight.detach())
                val_score = metrics[self.cfg.validation_metric]
                print(f"🔍 Validation {self.cfg.validation_metric}: {val_score:.4f}")

                if val_score > best_score + self.cfg.min_delta:
                    best_score = val_score
                    epochs_no_improve = 0
                    torch.save(self.model.state_dict(), self.cfg.model_save_path)
                    print(f"💾 New best model saved (score: {val_score:.4f})")
                else:
                    epochs_no_improve += 1
                    print(f"⚠️  No improvement for {epochs_no_improve} epoch(s)")
                    if epochs_no_improve >= self.cfg.patience:
                        print(f"⏹️ Early stopping at epoch {epoch}")
                        break

        print("✅ Training complete")
        # Load best checkpoint
        self.model.load_state_dict(torch.load(self.cfg.model_save_path, weights_only=True))
        print(f"🔄 Best model (score {best_score:.4f}) loaded")
