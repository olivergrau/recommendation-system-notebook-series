import torch
import numpy as np
from tqdm import tqdm
from codebase.two_tower.batching import batch_item_metadata

def hit_at_k(ranked_list, ground_truth, k):
    return int(ground_truth in ranked_list[:k])

def recall_at_k(ranked_list, ground_truth, k):
    return int(ground_truth in ranked_list[:k]) / 1.0

def ndcg_at_k(ranked_list, ground_truth, k):
    if ground_truth in ranked_list[:k]:
        idx = ranked_list.index(ground_truth)
        
        return 1.0 / np.log2(idx + 2)
    
    return 0.0

@torch.no_grad()
def evaluate_on_sampled_pool(model, val_data, item_pool, K=10, device="cuda"):
    """
    Evaluate model on val_data using your batch_item_metadata helper 
    to avoid any dtype/shape issues.
    """
    model.eval().to(device)

    hits, recalls, ndcgs = [], [], []

    for user_idx, pos_item_idx, neg_item_idxs in tqdm(val_data, desc="Evaluating"):
        # 1) build the list of raw dicts
        candidate_idxs = [pos_item_idx] + neg_item_idxs
        raw_meta = []
        for idx in candidate_idxs:
            m = item_pool[idx]
            raw_meta.append({
                # these three must be Python lists of ints
                "genre_ids":    m["genre_ids"].tolist()    if torch.is_tensor(m["genre_ids"])    else m["genre_ids"],
                "tag_ids":      m["tag_ids"].tolist()      if torch.is_tensor(m["tag_ids"])      else m["tag_ids"],
                "country_ids":  m["country_ids"].tolist()  if torch.is_tensor(m["country_ids"])  else m["country_ids"],
                # these must be ints
                "lang_id":      int(m["lang_id"].item())   if torch.is_tensor(m["lang_id"])      else int(m["lang_id"] or 0),
                # overview_emb stays a Tensor
                "overview_emb": m["overview_emb"],
                # numerical scalars
                "runtime":      float(m.get("runtime", 0.0)),
                "release_year_norm": float(m.get("release_year_norm", 0.0)),
                "budget_log":   float(m.get("budget_log", 0.0)),
            })

        # 2) delegate batching (padding, stacking, dtypes) to your helper
        item_batch = batch_item_metadata(raw_meta, device=device)

        # 3) build the user tensor and forward
        N = len(candidate_idxs)
        user_tensor = torch.full((N,), user_idx, dtype=torch.long, device=device)
        scores = model(user_tensor, item_batch).cpu().numpy()

        # 4) ranking + metrics
        ranked = np.argsort(-scores)
        ranked_items = [candidate_idxs[i] for i in ranked]

        hits.append(hit_at_k(ranked_items, pos_item_idx, K))
        recalls.append(recall_at_k(ranked_items, pos_item_idx, K))
        ndcgs.append(ndcg_at_k(ranked_items, pos_item_idx, K))

    return {
        f"Hit@{K}": np.mean(hits),
        f"Recall@{K}": np.mean(recalls),
        f"NDCG@{K}": np.mean(ndcgs),
    }