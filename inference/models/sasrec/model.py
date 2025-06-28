import torch
import torch.nn as nn
import torch.nn.functional as F

class SASRecEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        src2, attn_weights = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False  # → returns [B, num_heads, L, L]
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src, attn_weights


class SASRecEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])

    def forward(self, x, mask=None):
        attention_maps = []
        for layer in self.layers:
            x, attn = layer(x, src_mask=mask)
            attention_maps.append(attn)
        return x, attention_maps


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_seq_len: int = 50,
        embedding_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim

        # === Embedding Layers ===
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0) # +1 for padding
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)

        # === Custom Transformer Encoder ===
        encoder_layer = SASRecEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout_rate,
            batch_first=True
        )
        self.encoder = SASRecEncoder(encoder_layer, num_layers)

        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(embedding_dim)

        # === Output Projection ===
        self.output_layer = nn.Linear(embedding_dim, embedding_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def forward(self, input_seq):
        """
        input_seq: [B, L] tensor of item indices
        returns:   [B, D] embedding for last non-padding token
        """
        B, L = input_seq.size()
        device = input_seq.device

        item_emb = self.item_embedding(input_seq)
        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        pos_emb = self.position_embedding(pos_ids)

        x = self.dropout(item_emb + pos_emb)
        x = self.layer_norm(x)

        attn_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=1)

        x, _ = self.encoder(x, mask=attn_mask)

        # Use LAST non-padding position
        seq_lens = (input_seq != 0).sum(dim=1) - 1
        z = x[torch.arange(B), seq_lens]

        return self.output_layer(z)

    def get_attention_maps(self, input_seq):
        """
        Returns: list of attention maps [B, H, L, L] for each layer
        """
        B, L = input_seq.size()
        device = input_seq.device

        item_emb = self.item_embedding(input_seq)
        pos_ids = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        pos_emb = self.position_embedding(pos_ids)

        x = self.dropout(item_emb + pos_emb)
        x = self.layer_norm(x)

        attn_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=1)

        _, attention_maps = self.encoder(x, mask=attn_mask)
        return attention_maps

    def get_item_embedding(self, item_ids):
        return self.item_embedding(item_ids)
