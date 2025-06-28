import torch
from typing import List


def prepare_user_item_sequence(
    item_ids: List[str],
    item2idx: dict,
    max_seq_len: int = 80,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Converts a list of item IDs into a left-padded tensor suitable for SASRec.

    Args:
        item_ids (List[str]): List of item IDs (e.g. movieId as string)
        item2idx (dict): Mapping from item ID to SASRec index
        max_seq_len (int): Maximum length of sequence
        device (str): 'cpu' or 'cuda'

    Returns:
        torch.LongTensor: [1, max_seq_len] padded tensor
    """
    # Map to indices; skip unknowns
    sequence = [item2idx[iid] for iid in item_ids if iid in item2idx]

    # Truncate to most recent `max_seq_len`
    sequence = sequence[-max_seq_len:]

    # Left-pad with zeros
    pad_len = max_seq_len - len(sequence)
    padded_sequence = [0] * pad_len + sequence

    # Convert to tensor: shape (1, max_seq_len)
    return torch.tensor([padded_sequence], dtype=torch.long, device=device)
