# coding=utf-8

import numpy as np
import ctypes
import os


def compute_dcg_score(relevance_list):

    score = 0.0

    for rank, rel in enumerate(relevance_list):
        score += (np.power(2.0, rel) - 1.0) / np.log(rank + 2)

    return score


def compute_ndcg_score(reference, prediction):

    return compute_dcg_score(prediction) / compute_dcg_score(reference)


def load_c_ndcg_score():

    lib_name = "libranking.dll" if os.name == "nt" else "libranking.so"

    lib_path = os.path.join(os.path.dirname(__file__), lib_name)

    lib = ctypes.CDLL(lib_path)

    c_ndcg = lib.ndcg_score

    c_ndcg.restype = ctypes.c_double

    def compute_ndcg_score(reference, prediction):

        reference = list(reference)
        prediction = list(prediction)

        num_rels = len(reference)

        rel_array_type = ctypes.c_int * num_rels

        return c_ndcg(
            rel_array_type(*reference),
            rel_array_type(*prediction),
            ctypes.c_int(num_rels)
        )

    return compute_ndcg_score


try:
    compute_ndcg_score = load_c_ndcg_score()
except:
    print("cannot load c_ndcg_score, fallback to python version")


def compute_precision_at_k(reference, prediction):

    return np.sum(prediction, dtype=np.float32) / len(prediction)


def compute_recall_at_k(reference, prediction):

    return np.sum(prediction, dtype=np.float32) / len(reference)