import numpy as np
from random import sample
from scipy.sparse import csr_matrix, vstack

def evaluate_sparse_content_based(
    R_train: csr_matrix,
    R_test:  csr_matrix,
    X_items,
    recommend_func,           # recommend_top_n
    K: int = 10,
    max_users: int = 500,
    batch_size: int = None    # if None, use all eval_users in one batch
):
    # 1) find users in both train and test
    test_users  = np.unique(R_test.nonzero()[0])
    train_users = np.unique(R_train.nonzero()[0])
    eligible    = np.intersect1d(test_users, train_users)
    if eligible.size == 0:
        raise ValueError("No overlapping users between R_train and R_test")

    # 2) sample
    if eligible.size > max_users:
        eval_users = sample(list(eligible), max_users)
    else:
        eval_users = list(eligible)

    # prepare accumulators
    hits       = 0
    total_test = 0
    hit_users  = 0

    # 3) chunk evaluation
    if batch_size is None:
        batches = [eval_users]
    else:
        batches = [
            eval_users[i : i + batch_size]
            for i in range(0, len(eval_users), batch_size)
        ]

    for batch in batches:
        # build profile rows for this batch
        profiles = []
        for u in batch:
            row     = R_train.getrow(u)          # [1 × num_items]
            items   = row.indices
            weights = row.data.reshape(-1, 1)
            M       = X_items[items]
            if hasattr(M, "multiply"):
                W       = M.multiply(weights)
                prof    = W.sum(axis=0)
            else:
                prof    = (weights * M).sum(axis=0)
            norm = weights.sum()
            if norm > 0:
                prof = prof / norm
            # convert any numpy.matrix to sparse CSR
            if isinstance(prof, np.matrix):
                prof = csr_matrix(prof)
            profiles.append(prof)
        # stack into a [batch_size × num_features] CSR
        X_batch_profiles = vstack(profiles).tocsr()

        # 4) get recommendations for the whole batch
        recs_batch = recommend_func(
            X_batch_profiles,
            X_items,
            R=R_train,
            user_indices=batch,
            top_n=K
        )
        # ensure array of shape [batch_size, K]
        recs_batch = np.array(recs_batch)

        # 5) compute metrics for each user in batch
        for u, recs in zip(batch, recs_batch):
            true = set(R_test.getrow(u).indices)
            if not true:
                continue
            hits     += len(set(recs).intersection(true))
            total_test += len(true)
            hit_users += 1 if set(recs).intersection(true) else 0

    n = len(eval_users)
    precision = hits / (n * K)
    recall    = hits / total_test if total_test > 0 else 0
    hit_rate  = hit_users / n

    print(f"📊 Precision@{K}: {precision:.4f}")
    print(f"📊 Recall@{K}:    {recall:.4f}")
    print(f"📊 Hit Rate@{K}:  {hit_rate:.4f}")

    return precision, recall, hit_rate