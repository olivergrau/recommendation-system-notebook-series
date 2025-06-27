import os
import json
import pickle
import torch
from inference.codebase.twotower.model import SafeTwoTowerModel

def load_twotower_components(artifact_dir: str, device: str = "cpu"):
    print(f"📦 Loading Two-Tower components from {artifact_dir}...")

    # === Load ID maps ===
    with open(os.path.join(artifact_dir, "user_id_map.json")) as f:
        user2id = {int(k): int(v) for k, v in json.load(f).items()}

    with open(os.path.join(artifact_dir, "genre2id.json")) as f:
        genre2id = json.load(f)

    with open(os.path.join(artifact_dir, "tag2id.json")) as f:
        tag2id = json.load(f)

    with open(os.path.join(artifact_dir, "lang2id.json")) as f:
        lang2id = json.load(f)

    with open(os.path.join(artifact_dir, "country2id.json")) as f:
        country2id = json.load(f)

    with open(os.path.join(artifact_dir, "item_id_map.json")) as f:
        item2id = json.load(f)

    # === Rebuild Model ===
    model = SafeTwoTowerModel(
        num_users=len(user2id),
        num_genres=len(genre2id),
        num_tags=len(tag2id),
        num_languages=len(lang2id),
        num_countries=len(country2id),
        overview_emb_dim=768,
        embedding_dim=64,
        max_embedding_norm=1.0,
        dropout=0.2
    )
    model_path = os.path.join(artifact_dir, "best_model.pt")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    model.to(device)

    # === Load metadata ===
    with open(os.path.join(artifact_dir, "item_metadata.pkl"), "rb") as f:
        item_metadata_dict = pickle.load(f)

    overview_embeddings = torch.load(
        os.path.join(artifact_dir, "overview_embeddings.pt"),
        map_location=device,
        weights_only=True
    )

    return {
        "model": model,
        "item2id": item2id,
        "user2id": user2id,
        "genre2id": genre2id,
        "tag2id": tag2id,
        "lang2id": lang2id,
        "country2id": country2id,
        "item_metadata_dict": item_metadata_dict,
        "overview_embeddings": overview_embeddings,
    }
