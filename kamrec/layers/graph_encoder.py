# coding=utf-8

import torch
import torch.nn as nn
import dgl
import numpy as np
import dgl.function as fn

class GraphViewEncoder(nn.Module):

    CACHE_KEY = "graph_view_weight"

    def __init__(self, k, alpha, beta, x_drop_rate, edge_drop_rate, z_drop_rate, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.k = k
        self.alpha = alpha
        self.beta = beta

        self.gamma = torch.tensor(
            GraphViewEncoder.compute_gamma(alpha, beta, k)
        ).float()

        self.gammas = [
            torch.tensor(GraphViewEncoder.compute_gamma(alpha, beta, i)).float()
            for i in range(1, k + 1)
        ]

        self.x_drop_rate = x_drop_rate
        self.edge_drop_rate = edge_drop_rate
        self.z_drop_rate = z_drop_rate

        self.x_dropout = nn.Dropout(x_drop_rate)
        self.edge_dropout = nn.Dropout(edge_drop_rate)
        self.z_dropout = nn.Dropout(z_drop_rate)

    @classmethod
    def compute_gamma(cls, alpha, beta, k):
        return np.power(beta, k) + alpha * np.sum([np.power(beta, i) for i in range(k)])

    @classmethod
    def build_sorted_homo_graph(cls, user_item_edges, num_users=None, num_items=None):
        user_index, item_index = user_item_edges.T

        if num_users is None:
            num_users = np.max(user_index) + 1

        if num_items is None:
            num_items = np.max(item_index) + 1

        user_index = torch.tensor(user_index)
        item_index = torch.tensor(item_index)

        num_homo_nodes = num_users + num_items
        homo_item_index = item_index + num_users

        src = torch.concat(
            [user_index, homo_item_index, torch.arange(num_homo_nodes)],
            dim=0
        )
        dst = torch.concat(
            [homo_item_index, user_index, torch.arange(num_homo_nodes)],
            dim=0
        )

        graph = dgl.graph((src, dst), num_nodes=num_homo_nodes)

        assert graph.num_edges() == src.size(0)

        return graph

    @classmethod
    @torch.no_grad()
    def normalize_adjacency(cls, graph):
        cache_key = GraphViewEncoder.CACHE_KEY

        degrees = graph.in_degrees()
        src_norm = degrees.pow(-0.5)
        dst_norm = src_norm

        with graph.local_scope():
            graph.ndata["src_norm"] = src_norm
            graph.ndata["dst_norm"] = dst_norm
            graph.apply_edges(fn.u_mul_v("src_norm", "dst_norm", cache_key))
            normalized_weight = graph.edata[cache_key]

        graph.edata[cache_key] = normalized_weight

    def forward(self, graph, x, return_all=False):
        cache_key = GraphViewEncoder.CACHE_KEY
        GraphViewEncoder.normalize_adjacency(graph)

        edge_weight = graph.edata[cache_key]
        dropped_edge_weight = self.edge_dropout(edge_weight)

        initial_embeddings = self.x_dropout(x)
        propagated_embeddings = initial_embeddings

        if return_all:
            embedding_list = []

        with graph.local_scope():
            graph.edata[cache_key] = dropped_edge_weight

            for _ in range(self.k):
                graph.ndata["h"] = propagated_embeddings
                graph.update_all(fn.u_mul_e("h", cache_key, "m"), fn.sum("m", "h"))
                propagated_embeddings = graph.ndata.pop("h")

                propagated_embeddings = propagated_embeddings * self.beta + initial_embeddings * self.alpha

                if return_all:
                    embedding_list.append(propagated_embeddings)

        if not return_all:
            propagated_embeddings = propagated_embeddings / self.gamma
            propagated_embeddings = self.z_dropout(propagated_embeddings)
            return propagated_embeddings

        embedding_list = [
            embeddings / gamma
            for embeddings, gamma in zip(embedding_list, self.gammas)
        ]
        embedding_list = [self.z_dropout(embeddings) for embeddings in embedding_list]
        return embedding_list