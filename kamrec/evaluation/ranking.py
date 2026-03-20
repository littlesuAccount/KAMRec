# coding=utf-8

import numpy as np
import torch
from tqdm import tqdm

from kamrec.metrics.ranking import (
    compute_ndcg_score,
    compute_precision_at_k,
    compute_recall_at_k,
)
from kamrec.vector_search.vector_search import FaissVectorSearchEngine


def compute_user_ranking_scores(ground_truth_items, predicted_items, k_list, metrics):

    prediction_match = [1 if item in ground_truth_items else 0 for item in predicted_items]

    max_k = k_list[-1]

    if len(ground_truth_items) > max_k:
        ndcg_gold = [1] * max_k
    else:
        ndcg_gold = [1] * len(ground_truth_items) + [0] * (max_k - len(ground_truth_items))

    score_list = []

    for metric in metrics:

        if metric == "ndcg":
            metric_function = compute_ndcg_score
        elif metric == "precision":
            metric_function = compute_precision_at_k
        elif metric == "recall":
            metric_function = compute_recall_at_k
        else:
            raise Exception(f"Unknown metric: {metric}")

        for k in k_list:
            if metric == "ndcg":
                score_list.append(metric_function(ndcg_gold[:k], prediction_match[:k]))
            else:
                score_list.append(metric_function(ground_truth_items, prediction_match[:k]))

    return score_list


def evaluate_ranking_metrics(
        user_positive_items_dict,
        user_mask_items_dict,
        user_embeddings,
        item_embeddings,
        k_list=[10, 20],
        metrics=["ndcg"]
):

    vector_search_engine = FaissVectorSearchEngine(item_embeddings)

    if isinstance(user_embeddings, torch.Tensor):
        user_embeddings = user_embeddings.detach().cpu().numpy()
    else:
        user_embeddings = np.asarray(user_embeddings)

    user_indices = list(user_positive_items_dict.keys())
    embedded_users = user_embeddings[user_indices]

    max_mask_items_length = max(len(user_mask_items_dict[user]) for user in user_indices)

    _, predicted_items = vector_search_engine.search(
        embedded_users,
        top_k=k_list[-1] + max_mask_items_length
    )

    all_user_scores = []

    for user_id, predicted in tqdm(zip(user_indices, predicted_items), total=len(user_indices)):

        ground_truth_items = user_positive_items_dict[user_id]
        masked_items = user_mask_items_dict[user_id]

        filtered_prediction = [
            item for item in predicted if item not in masked_items
        ][:k_list[-1]]

        user_scores = compute_user_ranking_scores(
            ground_truth_items,
            filtered_prediction,
            k_list,
            metrics
        )

        all_user_scores.append(user_scores)

    all_user_scores = np.asarray(all_user_scores)

    metric_names = []
    for metric in metrics:
        for k in k_list:
            metric_names.append(f"{metric}@{k}")

    return dict(
        zip(metric_names, np.mean(all_user_scores, axis=0, keepdims=False))
    )