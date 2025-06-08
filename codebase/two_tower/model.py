import torch
import torch.nn as nn
import torch.nn.functional as F

class SafeTwoTowerModel(nn.Module):
    def __init__(
        self,
        num_users,
        num_genres,
        num_tags,
        num_languages,
        num_countries,
        overview_emb_dim=768,
        embedding_dim=64,
        max_embedding_norm=1.0,
        device=None,
        dropout=0.2
    ):
        super().__init__()
        # 1) Determine device
        self.device = device or torch.device("cpu")
        print(f"Initializing SafeTwoTowerModel on device: {self.device}")

        # 2) Define embeddings—no padding_idx here, we use -1 and mask later if needed
        self.user_embedding    = nn.Embedding(num_users + 1, embedding_dim, padding_idx=0)
        self.genre_embedding   = nn.Embedding(num_genres + 1, embedding_dim, padding_idx=0)
        self.tag_embedding     = nn.Embedding(num_tags + 1, embedding_dim, padding_idx=0)
        self.lang_embedding    = nn.Embedding(num_languages + 1, embedding_dim, padding_idx=0)
        self.country_embedding = nn.Embedding(num_countries + 1, embedding_dim, padding_idx=0)

        # 3) Overview projector
        self.overview_proj = nn.Linear(overview_emb_dim, embedding_dim)

        self.dropout = nn.Dropout(dropout)
        self.max_embedding_norm = max_embedding_norm

        # 4) Move all parameters & buffers to the target device
        self.to(self.device)

    def batch_item_metadata(self, item_list, pad_value=0):
        B = len(item_list)

        def pad_2d(list_of_lists, field_name=None, max_index=None):
            # create padded tensor directly on the correct device
            max_len = max(len(x) for x in list_of_lists)
            padded = torch.full((B, max_len), pad_value,
                                dtype=torch.long,
                                device=self.device)            

            return padded

        # inside batch_item_metadata
        lang_vals = [
            x["lang_id"] if x["lang_id"] is not None else 0
            for x in item_list
        ]

        return {
            "genre_ids": pad_2d(
                [x["genre_ids"] for x in item_list],
                field_name="genre_ids",
                max_index=self.genre_embedding.num_embeddings
            ),
            "tag_ids": pad_2d(
                [x["tag_ids"] for x in item_list],
                field_name="tag_ids",
                max_index=self.tag_embedding.num_embeddings
            ),
            "lang_id": torch.tensor(
                lang_vals,
                dtype=torch.long,
                device=self.device
            ),
            "country_ids": pad_2d(
                [x["country_ids"] for x in item_list],
                field_name="country_ids",
                max_index=self.country_embedding.num_embeddings
            ),
            "overview_emb": torch.stack(
                [x["overview_emb"].to(self.device) for x in item_list]
            )
        }

    def encode_user(self, user_idx):
        emb = self.user_embedding(user_idx.to(self.device))
        return self._normalize(emb)

    def encode_item(self, item_batch):        
        g = self.genre_embedding(item_batch["genre_ids"]).mean(dim=1)
        t = self.tag_embedding(item_batch["tag_ids"]).mean(dim=1)
        l = self.lang_embedding(item_batch["lang_id"])
        c = self.country_embedding(item_batch["country_ids"]).mean(dim=1)
        o = self.overview_proj(item_batch["overview_emb"])

        fused = (g + t + l + c + o) / 5.0
        fused = self.dropout(fused)
        return self._normalize(fused)

    def forward(self, user_idx, item_meta_list):
        # item_meta_list is a list of dicts from your collate_fn
        item_batch = self.batch_item_metadata(item_meta_list)
        user_emb = self.encode_user(user_idx)
        item_emb = self.encode_item(item_batch)

        return torch.sum(user_emb * item_emb, dim=-1)

    def _normalize(self, emb):
        norm = emb.norm(p=2, dim=-1, keepdim=True)
        capped = torch.clamp(norm, max=self.max_embedding_norm)
        
        return emb * (capped / (norm + 1e-6))
