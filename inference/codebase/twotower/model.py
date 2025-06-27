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
        self.user_embedding    = nn.Embedding(num_users, embedding_dim)
        self.genre_embedding   = nn.Embedding(num_genres + 1, embedding_dim, padding_idx=0)
        self.tag_embedding     = nn.Embedding(num_tags + 1, embedding_dim, padding_idx=0)
        self.lang_embedding    = nn.Embedding(num_languages + 1, embedding_dim, padding_idx=0)
        self.country_embedding = nn.Embedding(num_countries + 1, embedding_dim, padding_idx=0)

        # Project overview vectors
        self.overview_proj = nn.Linear(overview_emb_dim, embedding_dim)
        self.overview_weight = nn.Parameter(torch.tensor(1.0))

        # Gating parameters for each feature
        self.genre_gate     = nn.Parameter(torch.tensor(1.0))
        self.tags_gate      = nn.Parameter(torch.tensor(1.0))
        self.country_gate   = nn.Parameter(torch.tensor(1.0))
        self.language_gate  = nn.Parameter(torch.tensor(1.0))
        self.numerical_gate = nn.Parameter(torch.tensor(1.0))

        # Numerical feature projection
        self.num_dense = nn.Sequential(
            nn.Linear(3, embedding_dim),
            nn.ReLU()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.max_norm = max_embedding_norm

        self.item_encoder = self.encode_item
        self.user_encoder = self.encode_user
        self.embedding_dim = embedding_dim
        
        print(
            f"SafeTwoTowerModel initialized with {num_users} users, "
            f"{num_genres} genres, {num_tags} tags, "
            f"{num_languages} languages, {num_countries} countries, "
            f"embedding_dim={embedding_dim}, max_embedding_norm={max_embedding_norm}, "
            f"dropout={dropout}"
        )

    def encode_user(self, user_idx: torch.LongTensor) -> torch.Tensor:
        # -> [B, D], l2-normalized
        emb = self.user_embedding(user_idx)
        return F.normalize(emb, p=2, dim=1)

    def _mean_pool(self, ids: torch.LongTensor, emb_layer: nn.Embedding) -> torch.Tensor:
        # Mean-pool embeddings; returns zero if sequence length is zero
        B, L = ids.shape
        if L == 0:
            return torch.zeros((B, emb_layer.embedding_dim), device=ids.device)
        flat = ids.reshape(-1)
        offsets = torch.arange(0, B * L, L, device=ids.device)
        return F.embedding_bag(
            flat,
            emb_layer.weight,
            offsets=offsets,
            mode="mean",
            padding_idx=emb_layer.padding_idx
        )

    def encode_item(self, item_batch: dict, mask: list = None) -> torch.Tensor:
        """
        mask: list of feature types to skip, e.g., ['genre', 'tags']
        """
        mask = set(mask or [])
        vecs, gates = [], []

        # Genre
        if "genre" not in mask:
            g = self._mean_pool(item_batch["genre_ids"], self.genre_embedding)
            vecs.append(g); gates.append(self.genre_gate)

        # Tags
        if "tags" not in mask:
            t = self._mean_pool(item_batch["tag_ids"], self.tag_embedding)
            vecs.append(t); gates.append(self.tags_gate)

        # Country
        if "country" not in mask:
            c = self._mean_pool(item_batch["country_ids"], self.country_embedding)
            vecs.append(c); gates.append(self.country_gate)

        # Language
        if "language" not in mask:
            l = self.lang_embedding(item_batch["lang_id"])
            vecs.append(l); gates.append(self.language_gate)

        # Overview (Improved + Smart with gating)
        if "overview" not in mask:
            o_raw = item_batch["overview_emb"]
            o_norm = F.normalize(o_raw, p=2, dim=1)
            o_proj = self.overview_proj(o_norm) * self.overview_weight
            vecs.append(o_proj); gates.append(self.overview_weight)

        # Numerical
        if "numerical" not in mask:
            num_feats = torch.stack([
                item_batch["runtime"],
                item_batch["release_year_norm"],
                item_batch["budget_log"]
            ], dim=1)
            num_proj = self.num_dense(num_feats)
            vecs.append(num_proj); gates.append(self.numerical_gate)

        # Handle all-masked case
        if not vecs:
            D = self.user_embedding.embedding_dim
            return torch.zeros((item_batch["lang_id"].shape[0], D), device=item_batch["lang_id"].device)

        # Compute weighted sum: sum(w_i * v_i) / sum(w_i)
        # Align shapes: gates are scalar parameters
        gate_tensor = torch.stack([g.expand_as(v) for v, g in zip(vecs, gates)], dim=0)  # [F, B, D]
        vec_tensor  = torch.stack(vecs, dim=0)                                           # [F, B, D]
        weighted    = (gate_tensor * vec_tensor).sum(dim=0)                              # [B, D]
        weight_sum  = sum(gates)
        fused       = weighted / (weight_sum + 1e-6)

        # Dropout, norm, clamp
        dropped = self.dropout(fused)
        norms = dropped.norm(p=2, dim=1, keepdim=True)
        capped = torch.clamp(norms, max=self.max_norm)
        
        return dropped * (capped / (norms + 1e-6))

    def forward(self, user_idx: torch.LongTensor, item_batch: dict) -> torch.Tensor:
        ue = self.encode_user(user_idx)
        ie = self.encode_item(item_batch)
        return (ue * ie).sum(dim=1)
