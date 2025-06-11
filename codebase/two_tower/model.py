import torch
import torch.nn as nn
import torch.nn.functional as F

class SafeTwoTowerModel(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_genres: int,
        num_tags: int,
        num_languages: int,
        num_countries: int,
        overview_emb_dim: int = 768,
        embedding_dim: int = 64,
        max_embedding_norm: float = 1.0,
        dropout: float = 0.2
    ):
        super().__init__()
        # Embedding tables
        self.user_embedding    = nn.Embedding(num_users + 1, embedding_dim, padding_idx=0)
        self.genre_embedding   = nn.Embedding(num_genres  + 1, embedding_dim, padding_idx=0)
        self.tag_embedding     = nn.Embedding(num_tags    + 1, embedding_dim, padding_idx=0)
        self.lang_embedding    = nn.Embedding(num_languages + 1, embedding_dim, padding_idx=0)
        self.country_embedding = nn.Embedding(num_countries + 1, embedding_dim, padding_idx=0)

        # Project overview vectors
        self.overview_proj = nn.Linear(overview_emb_dim, embedding_dim)

        self.num_dense = nn.Sequential(
            nn.Linear(3, embedding_dim),
            nn.ReLU()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.max_norm = max_embedding_norm

        # Print model summary
        print(f"SafeTwoTowerModel initialized with {num_users} users, "
              f"{num_genres} genres, {num_tags} tags, "
              f"{num_languages} languages, {num_countries} countries, "
              f"embedding_dim={embedding_dim}, max_embedding_norm={max_embedding_norm}, "
              f"dropout={dropout}")

    def encode_user(self, user_idx: torch.LongTensor) -> torch.Tensor:
        # user_idx: [B]
        # -> [B, embedding_dim], l2-normalized
        emb = self.user_embedding(user_idx)
        
        return F.normalize(emb, p=2, dim=1)

    def _mean_pool(self, ids: torch.LongTensor, emb_layer: nn.Embedding) -> torch.Tensor:
        """
        ids: [B, L] (padded with 0)
        emb_layer.weight: [V, D]
        returns [B, D] = mean of embeddings per row
        """
        with torch.autocast(device_type=ids.device.type, enabled=False):
            B, L = ids.shape
            flat = ids.reshape(-1)  # [B*L]
            offsets = torch.arange(0, B * L, L, device=ids.device)
            
            return F.embedding_bag(
                flat,
                emb_layer.weight,
                offsets=offsets,
                mode="mean",
                padding_idx=emb_layer.padding_idx
            )


    def encode_item(self, item_batch: dict) -> torch.Tensor:
        """
        item_batch includes:
        - genre_ids [N, G]
        - tag_ids [N, T]
        - country_ids [N, C]
        - lang_id [N]
        - overview_emb [N, overview_emb_dim]
        - runtime [N]
        - release_year [N]
        - budget_log [N]
        Returns: [N, embedding_dim]
        """
        g = self._mean_pool(item_batch["genre_ids"],   self.genre_embedding)
        t = self._mean_pool(item_batch["tag_ids"],     self.tag_embedding)
        c = self._mean_pool(item_batch["country_ids"], self.country_embedding)
        l = self.lang_embedding(item_batch["lang_id"])
        o = self.overview_proj(item_batch["overview_emb"])

        # 🆕 Stack and transform numerical features
        num_feats = torch.stack([
            item_batch["runtime"],
            item_batch["release_year_norm"],
            item_batch["budget_log"]
        ], dim=1)  # [N, 3]

        num_proj = self.num_dense(num_feats)  # [N, D]

        # 🧠 Combine all signals
        fused = (g + t + c + l + o + num_proj) / 6.0
        dropped = self.dropout(fused)

        norms = dropped.norm(p=2, dim=1, keepdim=True)
        capped = torch.clamp(norms, max=self.max_norm)

        return dropped * (capped / (norms + 1e-6))


    def forward(self,
                user_idx: torch.LongTensor,
                item_batch: dict
    ) -> torch.Tensor:
        """
        user_idx:   [B] or [B*K]
        item_batch: dict of batched tensors with leading dim matching user_idx
        returns:    [B] or [B*K] scores
        """
        ue = self.encode_user(user_idx)       # [*, D]
        ie = self.encode_item(item_batch)     # [*, D]

        return (ue * ie).sum(dim=1)           # [*]
