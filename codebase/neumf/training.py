from dataclasses import dataclass
from codebase.neumf.dataset import NeuMFDataset
from codebase.neumf.neumf import NeuralMF
from codebase.neumf.evaluation import evaluate_model_batched
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.sparse import load_npz
import os
from tqdm import tqdm


@dataclass
class TrainingConfig:
    model_save_path: str
    user_input_path: str
    item_input_path: str
    labels_path: str
    R_train_path: str
    R_test_path: str

    embedding_dim: int = 16
    mlp_layers: list = (64, 32, 16, 8)
    lr: float = 1e-3
    batch_size: int = 8192
    num_epochs: int = 10
    eval_every: int = 2
    early_stopping_patience: int = 3
    eval_num_negatives: int = 100
    eval_k: int = 10
    device: str = "cuda"
    seed: int = 42


class NeuMFTrainer:
    def __init__(self, config: TrainingConfig):
        self.cfg = config
        self.device = torch.device(config.device)
        self._load_data_and_init_model()
        # We still delay loading R_train/R_test until first evaluation
        self.R_train = None
        self.R_test = None

    def _load_data_and_init_model(self):
        """
        1) Load user/item/label arrays from .npy
        2) Infer num_users, num_items from the max indices
        3) Initialize the model so that embeddings have the correct shape
        4) Create DataLoader
        5) Delete raw NumPy arrays
        """
        print("📦 Loading user/item/label arrays…")

        user_np = np.load(self.cfg.user_input_path)  # shape = (num_samples,)
        item_np = np.load(self.cfg.item_input_path)
        label_np = np.load(self.cfg.labels_path)

        # Infer number of users/items from the max index + 1
        num_users = int(user_np.max()) + 1
        num_items = int(item_np.max()) + 1

        print(f"Detected num_users={num_users}, num_items={num_items}")

        # 1) Build model with the correct dimensions right away
        self.model = NeuralMF(
            num_users=num_users,
            num_items=num_items,
            gmf_dim=self.cfg.embedding_dim,
            mlp_layers=self.cfg.mlp_layers
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.criterion = torch.nn.BCELoss()

        # 2) Create a Dataset + DataLoader
        dataset = NeuMFDataset(user_np, item_np, label_np)
        self.train_loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        # 3) Delete raw arrays immediately
        del user_np, item_np, label_np
        torch.cuda.empty_cache()

        print(f"🧠 Model initialized and data loader ready. Training on {self.device}")

    def _maybe_load_R(self):
        """
        Load sparse R_train/R_test and re-create optimizer if needed,
        but the model is already sized correctly (no re-init needed).
        """
        if self.R_train is None or self.R_test is None:
            print("📥 Loading R_train and R_test (sparse) from disk…")
            self.R_train = load_npz(self.cfg.R_train_path)
            self.R_test = load_npz(self.cfg.R_test_path)
            torch.cuda.empty_cache()

    def _train_one_epoch(self, model, dataloader, criterion, optimizer, device):
        model.train()
        total_loss = 0.0

        for batch in tqdm(dataloader, desc="Training", leave=False):
            users = batch["user"].to(device, non_blocking=True)
            items = batch["item"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(users, items)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            # Free per-batch tensors and any GPU scratch
            del users, items, labels, outputs, loss
            torch.cuda.empty_cache()

        avg_loss = total_loss / len(dataloader.dataset)
        return avg_loss

    def train(self):
        best_hit = -1
        epochs_no_improve = 0

        for epoch in range(1, self.cfg.num_epochs + 1):
            print(f"\n📦 Epoch {epoch}/{self.cfg.num_epochs}")
            train_loss = self._train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                criterion=self.criterion,
                optimizer=self.optimizer,
                device=self.device
            )
            print(f"🔧 Train Loss: {train_loss:.4f}")

            # Load R_train/R_test only once, right before the first evaluation
            self._maybe_load_R()

            if epoch % self.cfg.eval_every == 0:
                hit, ndcg, recall = evaluate_model_batched(
                    model=self.model,
                    R_train=self.R_train,
                    R_test=self.R_test,
                    k=self.cfg.eval_k,
                    num_negatives=self.cfg.eval_num_negatives,
                    batch_size=512,
                    device=self.device
                )
                print(
                    f"🎯 Hit@{self.cfg.eval_k}: {hit:.4f} | "
                    f"NDCG@{self.cfg.eval_k}: {ndcg:.4f} | "
                    f"Recall@{self.cfg.eval_k}: {recall:.4f}"
                )

                # Free any leftover GPU memory after evaluation
                torch.cuda.empty_cache()

                if hit > best_hit:
                    print(f"💾 New best Hit@{self.cfg.eval_k}: {hit:.4f}, saving model…")
                    best_hit = hit
                    epochs_no_improve = 0
                    os.makedirs(os.path.dirname(self.cfg.model_save_path), exist_ok=True)
                    torch.save(self.model.state_dict(), self.cfg.model_save_path)
                else:
                    epochs_no_improve += 1
                    print(f"⏸️ No improvement: {epochs_no_improve}/{self.cfg.early_stopping_patience}")

                if epochs_no_improve >= self.cfg.early_stopping_patience:
                    print("⛔ Early stopping triggered.")
                    break

        print("✅ Training complete. Restoring best model…")
        self.model.load_state_dict(torch.load(self.cfg.model_save_path))
        torch.cuda.empty_cache()
