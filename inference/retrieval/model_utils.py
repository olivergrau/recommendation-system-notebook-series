import torch

def prepare_single_item_batch(item_dict, device="cpu"):
    return {
        "genre_ids": torch.tensor([item_dict["genre_ids"]], device=device),
        "tag_ids": torch.tensor([item_dict["tag_ids"]], device=device),
        "country_ids": torch.tensor([item_dict["country_ids"]], device=device),
        "lang_id": torch.tensor([item_dict["lang_id"]], device=device),
        "overview_emb": item_dict["overview_emb"].unsqueeze(0).to(device), # already a tensor
        "runtime": torch.tensor([item_dict["runtime"]], device=device),
        "release_year_norm": torch.tensor([item_dict["release_year_norm"]], device=device),
        "budget_log": torch.tensor([item_dict["budget_log"]], device=device),
    }

def get_item_with_emb(item_metadata_dict, overview_embeddings, item_id):
    item = item_metadata_dict[item_id].copy()
    idx = item["overview_idx"]
    item["overview_emb"] = overview_embeddings[idx] # already a tensor
    
    return item
