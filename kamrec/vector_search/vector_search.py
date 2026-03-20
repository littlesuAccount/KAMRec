# coding=utf-8

import numpy as np
import torch
import faiss


class FaissVectorSearchEngine:

    def __init__(self, item_vectors):

        if isinstance(item_vectors, torch.Tensor):
            self.item_vectors = item_vectors.detach().cpu().numpy()
        else:
            self.item_vectors = np.asarray(item_vectors)

        self.embedding_dim = self.item_vectors.shape[1]

        self.index = faiss.IndexFlatIP(self.embedding_dim)

        self.index.add(self.item_vectors)

    def search(self, query_vectors, top_k=10):

        query_vectors = np.asarray(query_vectors)

        topk_scores, topk_indices = self.index.search(query_vectors, top_k)

        return topk_scores, topk_indices