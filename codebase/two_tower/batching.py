import torch

def batch_item_metadata(item_list, device, pad_value=0):
    B = len(item_list)

    def pad_2d(list_of_lists, field_name=None, max_index=None):
        max_len = max(len(x) for x in list_of_lists)
        padded = torch.full((B, max_len), pad_value,
                            dtype=torch.long, device=device)
        for i, lst in enumerate(list_of_lists):
            t = torch.tensor(lst, dtype=torch.long, device=device)
            padded[i, :len(lst)] = t

            if field_name and max_index is not None:
                invalid = t[(t >= max_index) & (t != pad_value)]
                if invalid.numel():
                    raise ValueError(f"{field_name} out-of-range: {invalid.tolist()}")

        return padded

    lang_vals = [
        x["lang_id"] if x["lang_id"] is not None else 0
        for x in item_list
    ]

    # 🆕 Numerical scalar values
    runtime_vals = torch.tensor(
        [x.get("runtime", 0.0) for x in item_list],
        dtype=torch.float32, device=device
    )

    release_year_vals = torch.tensor(
        [x.get("release_year_norm", 0.0) for x in item_list],
        dtype=torch.float32, device=device
    )

    budget_log_vals = torch.tensor(
        [x.get("budget_log", 0.0) for x in item_list],
        dtype=torch.float32, device=device
    )

    return {
        "genre_ids": pad_2d([x["genre_ids"] for x in item_list]),
        "tag_ids": pad_2d([x["tag_ids"] for x in item_list]),
        "lang_id": torch.tensor(lang_vals, dtype=torch.long, device=device),
        "country_ids": pad_2d([x["country_ids"] for x in item_list]),
        "overview_emb": torch.stack([x["overview_emb"] for x in item_list]),
        "runtime": runtime_vals,
        "release_year_norm": release_year_vals,
        "budget_log": budget_log_vals,
    }
