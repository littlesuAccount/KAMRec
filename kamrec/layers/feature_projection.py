import torch
import dgl
import torch.nn.functional as F
import dgl.function as fn

def l2_normalize(x, dim=-1):
    return x / (torch.norm(x, dim=dim, keepdim=True) + 1e-8)


def random_projection(x, output_dim):

    weight_shape = (x.shape[-1], output_dim)
    weight = torch.randn(weight_shape, device=x.device)

    projected = x @ weight
    projected = l2_normalize(projected, dim=-1)

    return projected


def compute_gcn_normalization_weight(graph, norm="both"):

    in_degs = graph.in_degrees().float()
    out_degs = graph.out_degrees().float()

    if isinstance(norm, (tuple, list)):
        src_norm = torch.pow(out_degs, norm[1])
        dst_norm = torch.pow(in_degs, norm[2])

    elif norm == "both":
        src_norm = torch.pow(out_degs, -0.5)
        dst_norm = torch.pow(in_degs, -0.5)

    elif norm == "right":
        src_norm = torch.ones_like(out_degs)
        dst_norm = torch.pow(in_degs, -1.0)

    elif norm == "left":
        src_norm = torch.pow(out_degs, -1.0)
        dst_norm = torch.ones_like(in_degs)

    else:
        raise NotImplementedError()

    with graph.local_scope():

        graph.ndata["src_norm"] = src_norm
        graph.ndata["dst_norm"] = dst_norm

        graph.apply_edges(fn.u_mul_v("src_norm", "dst_norm", "gcn_weight"))

        gcn_weight = graph.edata["gcn_weight"]

    return gcn_weight


def sign_feature_propagation_precompute(
        graph,
        node_features,
        propagation_steps,
        include_input,
        alpha=0.0,
        norm="both",
        remove_self_loop=False,
        input_drop_rate=0.0,
        edge_drop_rate=0.0
):

    if remove_self_loop:
        graph = dgl.remove_self_loop(graph)

    if isinstance(alpha, torch.Tensor):
        alpha = alpha.cpu()

    with torch.no_grad():

        if input_drop_rate > 0.0:
            node_features = F.dropout(node_features, input_drop_rate, training=True)

        cpu_features = node_features.cpu()

        propagated_feature_list = []

        if propagation_steps > 0:

            graph = graph.cpu()
            h = cpu_features

            with graph.local_scope():

                gcn_weight = compute_gcn_normalization_weight(graph, norm=norm).to(node_features.dtype)

                if edge_drop_rate > 0.0:
                    gcn_weight = F.dropout(gcn_weight, edge_drop_rate, training=True)

                graph.edata["gcn_weight"] = gcn_weight

                for step in range(propagation_steps):

                    graph.ndata["h"] = h
                    graph.update_all(fn.u_mul_e("h", "gcn_weight", "m"), fn.sum("m", "h"))

                    h = graph.ndata.pop("h")

                    h = (1.0 - alpha) * h + alpha * cpu_features

                    propagated_feature_list.append(h)

            del graph

    if include_input:
        propagated_feature_list = [cpu_features] + propagated_feature_list

    return propagated_feature_list