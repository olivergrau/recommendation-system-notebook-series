import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

def leave_n_out_split(df, N=3):
    """
    For each user, hold out their latest N ratings (by timestamp) as test.
    All earlier ratings go to the training set.

    Assumes 'user_idx', 'item_idx', 'rating', and 'timestamp' columns.
    """
    df = df.sort_values(by=['user_idx', 'timestamp'])

    train_rows = []
    test_rows = []

    grouped = df.groupby('user_idx')

    for _, group in grouped:
        if len(group) <= N:
            # Skip users with insufficient ratings
            continue

        # Split per user: last N ratings to test, rest to train
        test_rows.append(group.iloc[-N:])
        train_rows.append(group.iloc[:-N])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df  = pd.concat(test_rows).reset_index(drop=True)

    # Filter out test ratings for items not seen during training
    known_items = set(train_df['item_idx'].unique())
    test_df = test_df[test_df['item_idx'].isin(known_items)].reset_index(drop=True)

    # Ensure all test users exist in training set
    known_users = set(train_df['user_idx'].unique())
    test_df = test_df[test_df['user_idx'].isin(known_users)].reset_index(drop=True)

    return train_df, test_df

def leave_n_out_split_sparse(R: csr_matrix, N: int = 1):
    """
    Performs leave-N-out split directly on a sparse interaction matrix R.
    Returns two sparse CSR matrices: R_train and R_test.
    
    Parameters:
    - R: csr_matrix [num_users x num_items]
    - N: number of most recent items to hold out per user (by index position — assumes order correlates with time)

    Returns:
    - R_train: csr_matrix with all but N interactions per user
    - R_test:  csr_matrix with the latest N interactions per user
    """

    R = R.tocsr()
    num_users, num_items = R.shape

    R_train = lil_matrix((num_users, num_items), dtype=R.dtype)
    R_test  = lil_matrix((num_users, num_items), dtype=R.dtype)

    for user_idx in range(num_users):
        row = R.getrow(user_idx)
        item_indices = row.indices
        item_data    = row.data

        if len(item_indices) <= N:
            continue  # skip users with too few interactions

        # Assumption: item_indices are ordered by timestamp proxy (if using pre-sorted IDs)
        sorted_indices = np.argsort(item_data)[::-1] if len(item_data) == len(item_indices) else np.arange(len(item_indices))

        test_idx = sorted_indices[:N]
        train_idx = sorted_indices[N:]

        # Assign to train and test
        R_train[user_idx, item_indices[train_idx]] = item_data[train_idx]
        R_test[user_idx,  item_indices[test_idx]]  = item_data[test_idx]

    return R_train.tocsr(), R_test.tocsr()
