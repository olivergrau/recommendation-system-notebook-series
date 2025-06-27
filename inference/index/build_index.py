import sys
import os

# Ensure project root is on the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import json
import pickle
import torch
import numpy as np
import faiss
from tqdm import tqdm
from inference.retrieval.model_loader import load_twotower_components
from inference.retrieval.model_utils import get_item_with_emb, prepare_single_item_batch

# === Paths ===
artifact_dir = "../artifacts/two_tower"
output_dir = "../index/index_store"
os.makedirs(output_dir, exist_ok=True)

# print current working directory
print(f"Current working directory: {os.getcwd()}")

device = "cuda"  # You can set this to "cuda" if needed

# === Load model and metadata ===
components = load_twotower_components(artifact_dir, device=device)
model = components["model"]
item_metadata = components["item_metadata_dict"]
overview_embeddings = components["overview_embeddings"]
item_encoder = model.item_encoder

item2id = components["item2id"]

# Invert to get id2item: index ID → real item ID
id2item = {str(v): k for k, v in item2id.items()}

embedding_dim = model.embedding_dim
num_items = len(item_metadata)

# === Allocate numpy matrix for FAISS index ===
item_embedding_matrix = np.zeros((num_items, embedding_dim), dtype=np.float32)
faiss_idx2item = {}

print("🔄 Encoding items and building embedding matrix...")

for faiss_idx, item_id in enumerate(tqdm(item_metadata.keys())):
    item_raw = get_item_with_emb(item_metadata, overview_embeddings, item_id)
    model_input = prepare_single_item_batch(item_raw, device=device)

    with torch.no_grad():
        item_emb = item_encoder(model_input).cpu().numpy().squeeze()

    item_embedding_matrix[faiss_idx] = item_emb 
    faiss_idx2item[str(faiss_idx)] = id2item[str(item_id)]

# === Normalize embeddings for cosine similarity ===
faiss.normalize_L2(item_embedding_matrix)

# === Build FAISS index ===
print("📦 Building FAISS index...")
index = faiss.IndexFlatIP(embedding_dim)
index.add(item_embedding_matrix)

# === Save index and lookup ===
faiss.write_index(index, os.path.join(output_dir, "item_index.faiss"))

with open(os.path.join(output_dir, "faiss_idx2item.json"), "w") as f:
    json.dump(faiss_idx2item, f)

print("✅ Done. FAISS index and ID map saved.")
