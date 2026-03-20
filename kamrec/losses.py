# coding=utf-8

import torch
import numpy as np
import torch.nn.functional as F


def compute_infonce_bpr_loss(
        user_embeddings,
        item_embeddings,
        positive_edges,
        num_negative_samples=300,
        reduction="mean",
        hard_negative_candidates=None
):

    if isinstance(positive_edges, list):
        positive_edges = np.array(positive_edges)

    device = user_embeddings.device

    user_indices = positive_edges[:, 0]
    item_indices = positive_edges[:, 1]

    if isinstance(positive_edges, torch.Tensor):
        num_positive_edges = positive_edges.size(0)
    else:
        num_positive_edges = len(positive_edges)

    if hard_negative_candidates is None:

        num_items = item_embeddings.size(0)

        negative_item_indices = torch.randint(
            0,
            num_items,
            [num_positive_edges, num_negative_samples]
        ).to(device)

    else:

        candidate_negatives = hard_negative_candidates[item_indices]

        neg_cols = torch.randint(
            0,
            hard_negative_candidates.size(1),
            [num_positive_edges, num_negative_samples]
        ).to(device)

        neg_rows = torch.arange(num_positive_edges).unsqueeze(1).expand(-1, num_negative_samples).to(device)

        negative_item_indices = candidate_negatives[neg_rows, neg_cols]

    user_vec = user_embeddings[user_indices]

    pos_item_vec = item_embeddings[item_indices]

    neg_item_vec = item_embeddings[negative_item_indices]

    combined_items = torch.cat([pos_item_vec.unsqueeze(1), neg_item_vec], dim=1)

    logits = (combined_items @ user_vec.unsqueeze(-1)).squeeze(-1)

    loss = F.cross_entropy(
        logits,
        torch.zeros([num_positive_edges], dtype=torch.int64).to(device),
        reduction=reduction
    )

    return loss


def compute_bpr_loss(
        user_embeddings,
        item_embeddings,
        positive_edges,
        reduction="mean"
):

    return compute_infonce_bpr_loss(
        user_embeddings,
        item_embeddings,
        positive_edges,
        num_negative_samples=1,
        reduction=reduction
    )


def compute_l2_regularization(parameters):

    l2_loss = 0.0

    for param in parameters:
        l2_loss += param.pow(2).sum() * 0.5

    return l2_loss