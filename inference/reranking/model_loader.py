import json
import torch
from inference.models.sasrec.model import SASRec  # adjust import based on your folder structure


def load_item2idx(path: str) -> dict:
    """Load item2idx mapping from JSON."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_sasrec_model(artifact_dir: str, device: str = "cpu") -> tuple[SASRec, dict]:
    """
    Load trained SASRec model and item2idx mapping.

    Returns:
        model (SASRec): Loaded SASRec model
        item2idx (dict): Mapping from item IDs to indices
    """
    # Load item2idx
    item2idx_path = f"{artifact_dir}/item2idx.json"
    item2idx = load_item2idx(item2idx_path)

    # Instantiate model
    model = SASRec(
        num_items=len(item2idx),
        max_seq_len=80,
        embedding_dim=256,
        num_heads=4,
        num_layers=4,
        dropout_rate=0.2,
    )

    # Load weights
    model_path = f"{artifact_dir}/sasrec_model.pt"
    state_dict = torch.load(model_path, map_location=torch.device(device), weights_only=True)
    model.load_state_dict(state_dict)

    model.eval()
    model.to(device)

    return model, item2idx
