from tqdm import tqdm
import torch
import numpy as np
from torch.utils.data import DataLoader

def hit_at_k(ranked_items, ground_truth, k):
    return int(ground_truth in ranked_items[:k])

def dcg_at_k(ranked_items, ground_truths, k):
    """
    Compute DCG@k for multiple ground-truth items.
    ranked_items: list of item IDs in descending score order.
    ground_truths: set or list of the true item IDs for that user.
    """
    dcg = 0.0
    for i, item in enumerate(ranked_items[:k]):
        if item in ground_truths:
            dcg += 1.0 / np.log2(i + 2)  # i is zero-based
    return dcg

def idcg_at_k(num_relevant, k):
    """
    Compute ideal DCG for num_relevant relevant items in a top-k list.
    This is sum_{j=0}^{min(num_relevant, k)-1} (1 / log2(j + 2)).
    """
    top_n = min(num_relevant, k)
    return sum(1.0 / np.log2(j + 2) for j in range(top_n))

def ndcg_at_k(ranked_items, ground_truths, k):
    """
    True NDCG@k over multiple ground-truths.
    """
    if len(ground_truths) == 0:
        return 0.0
    dcg_val = dcg_at_k(ranked_items, ground_truths, k)
    idcg_val = idcg_at_k(len(ground_truths), k)
    return dcg_val / idcg_val

def recall_at_k(ranked_items, ground_truths, k):
    hits = sum([1 for gt in ground_truths if gt in ranked_items[:k]])
    return hits / len(ground_truths)

def evaluate_model_batched(
    model,
    R_train,
    R_test,
    k=10,
    num_negatives=100,
    batch_size=512,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    model.eval()
    num_users, num_items = R_train.shape
    all_items = np.arange(num_items)

    hits, ndcgs, recalls = [], [], []
    user_batches = []
    item_batches = []
    ground_truths_list = []

    for user in tqdm(range(num_users), desc="Evaluating", leave=False):
        gt_items = R_test[user].indices
        if len(gt_items) == 0:
            continue

        train_items = set(R_train[user].indices)
        candidate_pool = np.setdiff1d(all_items, list(train_items | set(gt_items)), assume_unique=True)

        if len(candidate_pool) < num_negatives:
            continue  # skip user if not enough negatives

        negatives = np.random.choice(candidate_pool, size=num_negatives, replace=False).tolist()
        candidates = negatives + list(gt_items)
        users = [user] * len(candidates)

        user_batches.append(users)
        item_batches.append(candidates)
        ground_truths_list.append(list(gt_items))

    # Flatten for model scoring
    flat_user = np.concatenate(user_batches)
    flat_item = np.concatenate(item_batches)

    user_tensor = torch.from_numpy(flat_user).to(device)
    item_tensor = torch.from_numpy(flat_item).to(device)

    with torch.no_grad():
        scores = []
        for i in tqdm(range(0, len(user_tensor), batch_size), desc="Scoring", leave=False):
            users_batch = user_tensor[i:i + batch_size]
            items_batch = item_tensor[i:i + batch_size]
            batch_scores = model(users_batch, items_batch)
            scores.append(batch_scores.cpu())
    scores = torch.cat(scores).numpy()

    # Per-user metrics
    offset = 0
    for user_idx in range(len(ground_truths_list)):
        candidates = item_batches[user_idx]
        gt_items = ground_truths_list[user_idx]
        group_scores = scores[offset:offset + len(candidates)]
        offset += len(candidates)

        ranked = [x for _, x in sorted(zip(group_scores, candidates), reverse=True)]

        ndcg = ndcg_at_k(ranked, set(gt_items), k)

        if len(gt_items) == 1:
            hit = hit_at_k(ranked, gt_items[0], k)            
            recall = hit  # same as Recall@K when there's only 1 ground truth
        else:
            hit = int(any(gt in ranked[:k] for gt in gt_items))            
            recall = recall_at_k(ranked, gt_items, k)

        hits.append(hit)
        ndcgs.append(ndcg)
        recalls.append(recall)

    return np.mean(hits), np.mean(ndcgs), np.mean(recalls)
