import numpy as np
import torch
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import LGConv
from torch_geometric.utils import add_self_loops, coalesce, dropout_edge

from Params import args
from kamrec.layers.diffusion_module import HierarchicalGaussianDiffusion, DiffusionDenoiser
from kamrec.layers.mlp_layers import MyLinear, MyMLP, get_activation
from kamrec.layers.graph_encoder import GraphViewEncoder

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


class AttentionTransformer(nn.Module):
    def __init__(
        self,
        in_units,
        att_units,
        out_units,
        ff_units_list,
        num_heads=1,
        drop_rate=0.0,
        att_h_drop_rate=0.0,
        att_drop_rate=0.0,
        ff_drop_rate=0.0,
        output_activation=None,
        output_drop_rate=0.0,
        output_ln=False,
        att_residual=True,
        ff_residual=True,
        ln=True,
    ) -> None:
        super().__init__()

        self.q_linear = MyLinear(in_units, att_units)
        self.k_linear = MyLinear(in_units, att_units)
        self.ff_units_list = ff_units_list

        if ln:
            self.ln = nn.LayerNorm(out_units)
        else:
            self.ln = None

        self.att_h_dropout = nn.Dropout(att_h_drop_rate)
        self.dropout = nn.Dropout(drop_rate)
        self.att_dropout = nn.Dropout(att_drop_rate)

        if len(ff_units_list) == 0:
            self.ff = None
        else:
            self.ff = MyMLP(
                out_units,
                ff_units_list,
                activation="prelu",
                drop_rate=drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True,
            )

        self.output_activation = get_activation(output_activation)
        self.output_dropout = nn.Dropout(ff_drop_rate)
        if len(ff_units_list) > 0:
            self.output_ln = nn.LayerNorm(ff_units_list[-1]) if output_ln else None
        else:
            self.output_ln = None

        self.att_residual = att_residual
        self.ff_residual = ff_residual
        self.num_heads = num_heads

    def forward(self, q, k, return_all=False):
        q_proj = self.q_linear(q)
        k_proj = self.k_linear(k)
        v_proj = k

        q_heads = torch.concat(q_proj.split(q_proj.size(-1) // self.num_heads, dim=-1), dim=0)
        k_heads = torch.concat(k_proj.split(k_proj.size(-1) // self.num_heads, dim=-1), dim=0)
        v_heads = torch.concat(v_proj.split(v_proj.size(-1) // self.num_heads, dim=-1), dim=0)

        sim = q_heads @ k_heads.transpose(-2, -1)
        sim /= q_heads.size(-1) ** 0.5
        sim_logits = sim
        sim = F.softmax(sim, dim=-1)
        sim = self.att_dropout(sim)

        att_output = sim @ v_heads
        att_output = torch.concat(att_output.split(q.size(0), dim=0), dim=-1)
        raw_att_output = att_output

        if self.att_residual:
            att_output = att_output * 0.1 + q * 0.9
        if self.ln is not None:
            att_output = self.ln(att_output)

        att_output = self.att_h_dropout(att_output)

        if self.ff is None:
            ff_output = att_output
        else:
            ff_output = self.ff(att_output.squeeze(1)).unsqueeze(1)
            if self.ff_residual:
                ff_output = ff_output + att_output
            if self.output_ln is not None:
                ff_output = self.output_ln(ff_output)
            ff_output = self.output_activation(ff_output)
            ff_output = self.output_dropout(ff_output)

        if return_all:
            return ff_output, raw_att_output, sim_logits
        return ff_output


class MultimodalFeatureMLP(nn.Module):
    def __init__(
        self,
        feat_drop_rate,
        item_v_in_channels=None,
        item_v_hidden_channels_list=None,
        item_t_in_channels=None,
        item_t_hidden_channels_list=None,
        item_hidden_channels_list=None,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.user_input_dropout = nn.Dropout(p=feat_drop_rate)
        self.item_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_v_mlp = MyMLP(
            item_v_in_channels,
            item_v_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=feat_drop_rate,
            output_bn=True,
        )
        self.item_v_input_dropout = nn.Dropout(p=feat_drop_rate)

        self.item_t_mlp = MyMLP(
            item_t_in_channels,
            item_t_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=feat_drop_rate,
            output_bn=True,
        )
        self.item_t_input_dropout = nn.Dropout(p=feat_drop_rate)

        item_v_out_channels = (
            item_v_hidden_channels_list[-1]
            if len(item_v_hidden_channels_list) > 0
            else item_v_in_channels
        )
        item_t_out_channels = (
            item_t_hidden_channels_list[-1]
            if len(item_t_hidden_channels_list) > 0
            else item_t_in_channels
        )

        self.item_mlp = MyMLP(
            item_v_out_channels + item_t_out_channels,
            item_hidden_channels_list,
            activation="prelu",
            drop_rate=feat_drop_rate,
            bn=True,
            output_activation="prelu",
            output_drop_rate=0.0,
            output_bn=True,
        )

    def forward(self, item_visual_features, item_text_features):
        item_visual_hidden = self.item_v_input_dropout(item_visual_features)
        item_visual_hidden = self.item_v_mlp(item_visual_hidden)

        item_text_hidden = self.item_t_input_dropout(item_text_features)
        item_text_hidden = self.item_t_mlp(item_text_hidden)

        item_hidden = torch.cat([item_visual_hidden, item_text_hidden], dim=-1)
        item_hidden = self.item_mlp(item_hidden)

        return item_hidden


class KAMRec(nn.Module):
    def __init__(
        self,
        k_e,
        k_t,
        k_v,
        alpha,
        beta,
        input_feat_drop_rate,
        feat_drop_rate,
        user_x_drop_rate,
        item_x_drop_rate,
        edge_drop_rate,
        z_drop_rate,
        user_in_channels=None,
        user_hidden_channels_list=None,
        item_v_in_channels=None,
        item_v_hidden_channels_list=None,
        item_t_in_channels=None,
        item_t_hidden_channels_list=None,
        bn=True,
        num_clusters=0,
        num_samples=0,
        use_dual=False,
        user_interest=None,
        item_category_edges=None,
        train_user_item_matrix=None,
    ):
        super().__init__()

        self.collaborative_view_encoder = (
            GraphViewEncoder(k_e, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_e >= 0 else None
        )
        self.text_view_encoder = (
            GraphViewEncoder(k_t, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_t >= 0 else None
        )
        self.visual_view_encoder = (
            GraphViewEncoder(k_v, alpha, beta, 0.0, edge_drop_rate, 0.0) if k_v >= 0 else None
        )

        self.z_dropout = nn.Dropout(z_drop_rate)

        if user_hidden_channels_list is not None:
            raise Exception()

        self.user_gnn_input_dropout = nn.Dropout(user_x_drop_rate)
        self.item_gnn_input_dropout = nn.Dropout(item_x_drop_rate)
        self.use_dual = use_dual
        self.num_samples = num_samples

        self.collaborative_transformer = AttentionTransformer(
            user_in_channels,
            16,
            user_in_channels,
            ff_units_list=[],
            att_residual=True,
            ff_residual=False,
            drop_rate=0.0,
            ln=False,
        )

        self.text_transformer = AttentionTransformer(
            item_t_in_channels,
            4,
            item_t_in_channels,
            ff_units_list=item_t_hidden_channels_list,
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate,
            ln=False,
        )

        self.visual_transformer = AttentionTransformer(
            item_v_in_channels,
            4,
            item_v_in_channels,
            ff_units_list=item_v_hidden_channels_list,
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=input_feat_drop_rate,
            drop_rate=feat_drop_rate,
            ln=False,
        )

        self.knowledge_transformer = AttentionTransformer(
            user_in_channels,
            4,
            user_in_channels,
            ff_units_list=[],
            att_residual=True,
            ff_residual=False,
            att_h_drop_rate=0.0,
            drop_rate=feat_drop_rate,
            ln=False,
        )

        self.text_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_t_in_channels]) / np.sqrt(item_t_in_channels),
            requires_grad=False,
        )
        self.visual_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, item_v_in_channels]) / np.sqrt(item_v_in_channels),
            requires_grad=False,
        )
        self.knowledge_memory = nn.parameter.Parameter(
            torch.randn([1, num_clusters, user_in_channels]) / np.sqrt(user_in_channels),
            requires_grad=False,
        )

        self.text_feature_encoder = nn.Sequential(
            MyMLP(
                item_t_in_channels,
                item_t_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True,
            )
        )

        self.visual_feature_encoder = nn.Sequential(
            MyMLP(
                item_v_in_channels,
                item_v_hidden_channels_list,
                activation="prelu",
                drop_rate=feat_drop_rate,
                bn=True,
                output_activation="prelu",
                output_drop_rate=0.0,
                output_bn=True,
            )
        )

        self.input_feature_dropout = nn.Dropout(input_feat_drop_rate)
        self.ema_alpha = 0.1

        current_device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

        self.hierarchical_diffusion = HierarchicalGaussianDiffusion(
            args.noise_scale,
            args.noise_min,
            args.noise_max,
            args.steps,
        ).to(current_device)

        out_dims = eval(f"[{user_in_channels}]") + [user_in_channels]
        in_dims = out_dims[::-1]

        self.visual_diffusion_denoiser = DiffusionDenoiser(
            in_dims,
            out_dims,
            args.d_emb_size,
            norm=args.norm,
        ).to(current_device)

        self.text_diffusion_denoiser = DiffusionDenoiser(
            in_dims,
            out_dims,
            args.d_emb_size,
            norm=args.norm,
        ).to(current_device)

        self.id_diffusion_denoiser = DiffusionDenoiser(
            in_dims,
            out_dims,
            args.d_emb_size,
            norm=args.norm,
        ).to(current_device)

        self.graph_propagation = LGConv(normalize=True).to(current_device)
        self.user_entity_embedding = nn.Embedding(args.user + args.item, user_in_channels).to(current_device)

        self.message_drop_rate = args.message_drop_rate
        self.message_dropout = nn.Dropout(p=self.message_drop_rate).to(current_device)
        self.graph_layer_num = args.LGCN_layer
        self.eps = args.eps
        self.edge_drop = args.edge_drop
        self.add_self_loops_to_knowledge_graph = args.add_self_loops_overall_graph

        src_interest = user_interest["uid"].to_list() + user_interest["interest"].to_list()
        tgt_interest = user_interest["interest"].to_list() + user_interest["uid"].to_list()

        src_category = item_category_edges["iid"].to_list() + item_category_edges["category"].to_list()
        tgt_category = item_category_edges["category"].to_list() + item_category_edges["iid"].to_list()

        src_user_item = train_user_item_matrix["userID"].to_list() + train_user_item_matrix["itemID"].to_list()
        tgt_user_item = train_user_item_matrix["itemID"].to_list() + train_user_item_matrix["userID"].to_list()

        knowledge_graph_edge_index = [src_user_item, tgt_user_item]
        knowledge_graph_edge_index[0].extend(src_interest)
        knowledge_graph_edge_index[1].extend(tgt_interest)
        knowledge_graph_edge_index[0].extend(src_category)
        knowledge_graph_edge_index[1].extend(tgt_category)

        user_side_edge_index = [src_interest + src_user_item, tgt_interest + tgt_user_item]
        item_side_edge_index = [src_category + src_user_item, tgt_category + tgt_user_item]

        user_side_edge_index = torch.LongTensor(user_side_edge_index)
        user_side_edge_index = coalesce(user_side_edge_index)
        user_side_graph = Data(edge_index=user_side_edge_index.contiguous()).to(current_device)
        print(f"Is user side no duplicate edge: {user_side_graph.is_coalesced()}")
        self.user_side_graph = user_side_graph

        item_side_edge_index = torch.LongTensor(item_side_edge_index)
        item_side_edge_index = coalesce(item_side_edge_index)
        item_side_graph = Data(edge_index=item_side_edge_index.contiguous()).to(current_device)
        print(f"Is item side no duplicate edge: {item_side_graph.is_coalesced()}")
        self.item_side_graph = item_side_graph

        knowledge_graph_edge_index = torch.LongTensor(knowledge_graph_edge_index)
        knowledge_graph_edge_index = coalesce(knowledge_graph_edge_index)
        knowledge_graph = Data(edge_index=knowledge_graph_edge_index.contiguous()).to(current_device)
        print(f"Is overall graph no duplicate edge: {knowledge_graph.is_coalesced()}")
        self.knowledge_graph = knowledge_graph

        self.knowledge_aware_fusion_agent = KnowledgeAwareFusionAgent(user_in_channels)
        self.fusion_value_network = FusionValueNetwork(user_in_channels).to(current_device)
        self.fusion_policy_config = FusionPolicyConfig()
        self.ppo = FusionPolicyOptimizer(
            policy_net=self.knowledge_aware_fusion_agent,
            value_net=self.fusion_value_network,
            config=self.fusion_policy_config,
        )
        self.rl_reward_scale = getattr(args, "rl_reward_scale", 10.0)

    def forward(
        self,
        g,
        user_embeddings,
        item_visual_features,
        item_text_features,
        item_embeddings=None,
        return_all=False,
        a_indices=None,
        b_indices=None,
    ):
        item_visual_features = self.input_feature_dropout(item_visual_features)
        item_text_features = self.input_feature_dropout(item_text_features)

        encoded_text_features = self.text_feature_encoder(item_text_features)
        encoded_visual_features = self.visual_feature_encoder(item_visual_features)

        num_users = user_embeddings.size(0)
        user_h = user_embeddings

        if self.collaborative_view_encoder is not None:
            collaborative_view = self.collaborative_view_encoder(
                g,
                torch.cat(
                    [
                        self.user_gnn_input_dropout(user_h),
                        torch.zeros_like(encoded_text_features)
                        if item_embeddings is None
                        else self.item_gnn_input_dropout(item_embeddings),
                    ],
                    dim=0,
                ),
            )
        else:
            collaborative_view = None

        if self.text_view_encoder is not None:
            text_view = self.text_view_encoder(
                g,
                torch.cat(
                    [
                        torch.zeros_like(user_h),
                        self.item_gnn_input_dropout(encoded_text_features),
                    ],
                    dim=0,
                ),
            )
        else:
            text_view = None

        if self.visual_view_encoder is not None:
            visual_view = self.visual_view_encoder(
                g,
                torch.cat(
                    [
                        torch.zeros_like(user_h),
                        self.item_gnn_input_dropout(encoded_visual_features),
                    ],
                    dim=0,
                ),
            )
        else:
            visual_view = None

        fused_multimodal_view = None
        for hidden in [collaborative_view, text_view, visual_view]:
            if hidden is not None:
                if fused_multimodal_view is None:
                    fused_multimodal_view = hidden
                else:
                    fused_multimodal_view = fused_multimodal_view + hidden

        text_view = text_view.to(device)
        visual_view = visual_view.to(device)

        visual_diffusion_loss, text_view_delta = self.hierarchical_diffusion.training_losses(
            self.visual_diffusion_denoiser,
            text_view,
            collaborative_view,
        )
        text_diffusion_loss, visual_view_delta = self.hierarchical_diffusion.training_losses(
            self.text_diffusion_denoiser,
            visual_view,
            collaborative_view,
        )

        text_view += text_view_delta
        visual_view += visual_view_delta

        fused_multimodal_view = self.z_dropout(fused_multimodal_view)
        collaborative_view = self.z_dropout(collaborative_view) if collaborative_view is not None else None
        text_view = self.z_dropout(text_view) if text_view is not None else None
        visual_view = self.z_dropout(visual_view) if visual_view is not None else None

        num_items = item_visual_features.size(0)
        item_multimodal_embeddings = fused_multimodal_view[num_users:]
        sampled_item_indices = torch.randint(0, num_items, [fused_multimodal_view.size(0), self.num_samples])
        sampled_item_memory = item_multimodal_embeddings[sampled_item_indices]
        sampled_item_memory = torch.concat([fused_multimodal_view.unsqueeze(1), sampled_item_memory], dim=1)

        user_side_view = self.encode_graph_view(
            edge_index=self.user_side_graph.edge_index,
            perturbed=None,
            mess_drop=False,
        )
        item_side_view = self.encode_graph_view(
            edge_index=self.item_side_graph.edge_index,
            perturbed=None,
            mess_drop=False,
        )

        if self.add_self_loops_to_knowledge_graph:
            knowledge_graph_edge_index, _ = add_self_loops(self.knowledge_graph.edge_index)
        else:
            knowledge_graph_edge_index = self.knowledge_graph.edge_index

        if self.edge_drop > 0.0:
            used_edge_index, _ = dropout_edge(
                edge_index=knowledge_graph_edge_index,
                force_undirected=True,
                p=self.edge_drop,
                training=self.training,
            )
            knowledge_collaborative_view = self.encode_graph_view(
                edge_index=used_edge_index,
                mess_drop=True,
            )
        else:
            knowledge_collaborative_view = self.encode_graph_view(
                edge_index=knowledge_graph_edge_index,
                mess_drop=True,
            )

        collaborative_user_embeddings = fused_multimodal_view[:num_users]
        collaborative_item_embeddings = fused_multimodal_view[num_users:]

        text_user_embeddings = text_view[:num_users]
        text_item_embeddings = text_view[num_users:]
        visual_user_embeddings = visual_view[:num_users]
        visual_item_embeddings = visual_view[num_users:]

        similarity_loss = 1 - F.cosine_similarity(collaborative_user_embeddings, text_user_embeddings).mean()
        similarity_loss += 1 - F.cosine_similarity(collaborative_item_embeddings, text_item_embeddings).mean()
        similarity_loss += 1 - F.cosine_similarity(collaborative_user_embeddings, visual_user_embeddings).mean()
        similarity_loss += 1 - F.cosine_similarity(collaborative_item_embeddings, visual_item_embeddings).mean()

        fused_multimodal_view = fused_multimodal_view + args.res * knowledge_collaborative_view

        if self.training:
            heterogeneous_fusion_view, value_estimate, log_prob = self.ppo.get_action(
                state=fused_multimodal_view,
                user_side_UI=user_side_view,
                item_side_UI=item_side_view,
                training=self.training,
            )

            fusion_alignment_loss = self.mean_over_non_batch_dims(
                (heterogeneous_fusion_view - fused_multimodal_view) ** 2
            )

            heterogeneous_fusion_view_norm = F.normalize(heterogeneous_fusion_view, p=2, dim=-1)
            fused_multimodal_view_norm = F.normalize(fused_multimodal_view, p=2, dim=-1)
            cos_sim = F.cosine_similarity(
                heterogeneous_fusion_view_norm,
                fused_multimodal_view_norm,
                dim=-1,
            ).mean()
            cos_sim_normalized = (cos_sim + 1.0) / 2.0

            reward = (
                -self.rl_reward_scale * fusion_alignment_loss
                + self.rl_reward_scale * cos_sim_normalized
            )
            reward = reward.mean()
            reward = torch.clamp(
                reward,
                min=-self.rl_reward_scale,
                max=self.rl_reward_scale,
            )

            self.ppo.store_trajectory(reward.item())
        else:
            heterogeneous_fusion_view = self.knowledge_aware_fusion_agent(
                user_side_view,
                item_side_view,
                fused_multimodal_view,
            )
            reward = torch.tensor(0.0, device=fused_multimodal_view.device)

        cross_view_alignment_loss = self.mean_over_non_batch_dims((user_side_view - fused_multimodal_view) ** 2)
        cross_view_alignment_loss += self.mean_over_non_batch_dims((item_side_view - fused_multimodal_view) ** 2)
        fusion_alignment_loss = self.mean_over_non_batch_dims(
            (heterogeneous_fusion_view - fused_multimodal_view) ** 2
        )

        final_node_embeddings = fused_multimodal_view + args.res_mm * heterogeneous_fusion_view

        if return_all:
            return (
                final_node_embeddings,
                collaborative_view,
                text_view,
                visual_view,
                encoded_text_features,
                encoded_visual_features,
                sampled_item_memory,
                visual_diffusion_loss.mean(),
                text_diffusion_loss.mean(),
                similarity_loss,
                cross_view_alignment_loss.mean(),
                fusion_alignment_loss.mean(),
                reward.item(),
            )

        return final_node_embeddings

    def compute_contrastive_loss(self, embeddings_1, embeddings_2, nodes, temp):
        embeddings_1 = F.normalize(embeddings_1, p=2)
        embeddings_2 = F.normalize(embeddings_2, p=2)
        picked_embeddings_1 = embeddings_1[nodes]
        picked_embeddings_2 = embeddings_2[nodes]
        numerator = t.exp(t.sum(picked_embeddings_1 * picked_embeddings_2, dim=-1) / temp)
        denominator = t.exp(picked_embeddings_1 @ embeddings_2.T / temp).sum(-1)
        return -t.log(numerator / denominator).mean()

    def encode_graph_view(self, x=None, edge_index=None, perturbed=False, mess_drop=False, layer_num=None):
        if x is None:
            embeddings = self.user_entity_embedding.weight
        else:
            embeddings = x

        if self.message_drop_rate > 0.0 and mess_drop:
            embeddings = self.message_dropout(embeddings)

        all_layer_embeddings = [embeddings]

        if layer_num is not None:
            layer_count = layer_num
        else:
            layer_count = self.graph_layer_num

        for _ in range(layer_count):
            if edge_index is None:
                embeddings = self.graph_propagation(embeddings, self.edge_index)
            else:
                embeddings = self.graph_propagation(embeddings, edge_index)

            if perturbed:
                random_noise = torch.rand_like(embeddings).to(device)
                embeddings += torch.sign(embeddings) * F.normalize(random_noise, dim=-1) * self.eps

            all_layer_embeddings.append(embeddings)

        all_layer_embeddings = torch.stack(all_layer_embeddings, dim=1)
        all_layer_embeddings = torch.mean(all_layer_embeddings, dim=1)
        return all_layer_embeddings

    def mean_over_non_batch_dims(self, tensor):
        return tensor.mean(dim=list(range(1, len(tensor.shape))))


class KnowledgeAwareFusionAgent(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

        self.visual_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Softmax(dim=-1),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Softmax(dim=-1),
        )

        self.cross_modal_interaction = CrossModalInteraction(d_model)
        self.modal_gate = ModalityGate(d_model)
        self.graph_gate = GraphViewGate(d_model)
        self.final_fusion = FinalFusionLayer(d_model)

    def forward(self, user_side_UI, item_side_UI, combined_h):
        graph_fused = self.graph_gate(user_side_UI, item_side_UI, combined_h)
        final_output = self.final_fusion(user_side_UI, item_side_UI, combined_h, graph_fused)
        return final_output


class CrossModalInteraction(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.attention = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)

        self.visual_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.Softmax(dim=-1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        self.text_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.Softmax(dim=-1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, visual, text):
        combined = torch.stack([visual, text], dim=1)
        attended, _ = self.attention(combined, combined, combined)
        visual_attended = attended[:, 0, :]
        text_attended = attended[:, 1, :]
        visual_enhanced = self.visual_ffn(visual_attended + visual)
        text_enhanced = self.text_ffn(text_attended + text)
        return visual_enhanced, text_enhanced


class ModalityGate(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Softmax(dim=-1),
            nn.Linear(d_model, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, visual, text):
        combined = torch.cat([visual, text], dim=-1)
        weights = self.gate_layer(combined)
        visual_weight = weights[:, 0].unsqueeze(-1)
        text_weight = weights[:, 1].unsqueeze(-1)
        fused_multimodal = visual_weight * visual + text_weight * text
        return fused_multimodal


class GraphViewGate(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.user_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

        self.item_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )

    def forward(self, user_side, item_side, multimodal):
        user_gate = self.user_gate(torch.cat([user_side, multimodal], dim=-1))
        user_fused = user_gate * user_side + (1 - user_gate) * multimodal

        item_gate = self.item_gate(torch.cat([item_side, multimodal], dim=-1))
        item_fused = item_gate * item_side + (1 - item_gate) * multimodal

        combined = torch.cat([user_fused, item_fused], dim=-1)
        graph_fused = self.fusion_layer(combined)
        return graph_fused


class FinalFusionLayer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 4),
            nn.Softmax(dim=-1),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )

    def forward(self, user_side, item_side, combined_h, graph_fused):
        features = [user_side, item_side, combined_h, graph_fused]
        combined = torch.cat(features, dim=-1)
        weights = self.attention(combined)
        weighted_sum = sum(weights[:, i:i + 1] * features[i] for i in range(4))
        output = self.output_proj(weighted_sum)
        return output


class FusionPolicyConfig:
    def __init__(self):
        self.gamma = 0.99
        self.lamda = 0.95
        self.clip_epsilon = 0.2
        self.vf_coef = 0.5
        self.ent_coef = 0.0
        self.rl_lr = args.rl_lr
        self.rl_batch_size = 512
        self.rl_update_times = 3
        self.rl_reward_scale = 10.0
        self.rl_update_freq = args.rl_update_freq
        self.max_buffer_size = 10000


class FusionValueNetwork(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, 1)
        self.act = nn.ReLU()

    def forward(self, state):
        x = self.act(self.fc1(state))
        value = self.fc2(x)
        return value.squeeze(-1)


class FusionPolicyOptimizer:
    def __init__(self, policy_net, value_net, config):
        self.policy_net = policy_net
        self.value_net = value_net
        self.config = config
        self.optimizer = torch.optim.Adam(
            list(self.policy_net.parameters()) + list(self.value_net.parameters()),
            lr=config.rl_lr,
            weight_decay=1e-6,
        )

        self.buffer = {
            "policy_losses": [],
            "value_losses": [],
            "rewards": [],
        }
        self.max_scalar_buffer = 100
        self.noise_std = 0.05
        self.training = True

    def add_noise(self, action):
        if not self.training:
            return action
        noise = torch.randn_like(action, device=action.device) * self.noise_std
        action = action + noise
        return action

    def get_action(self, state, user_side_UI, item_side_UI, training=True):
        self.training = training
        action = self.policy_net(user_side_UI, item_side_UI, state)
        if training:
            action = self.add_noise(action)
        value = self.value_net(state)
        return action, value.mean().item(), None

    def store_trajectory(self, reward):
        if len(self.buffer["rewards"]) >= self.max_scalar_buffer:
            if self.buffer["rewards"]:
                self.buffer["rewards"].pop(0)
        self.buffer["rewards"].append(reward)

    def clear_buffer(self):
        for key in self.buffer.keys():
            self.buffer[key] = []

    def update(self):
        if len(self.buffer["rewards"]) == 0:
            return 0.0, 0.0

        avg_reward = np.mean(self.buffer["rewards"])
        target_value = torch.tensor(
            avg_reward,
            device=next(self.policy_net.parameters()).device,
            dtype=torch.float32,
        )

        policy_loss = 0.0
        value_loss = 0.0

        for _ in range(1):
            dummy_state = torch.randn(
                128,
                next(self.policy_net.parameters()).shape[-1],
                device=next(self.policy_net.parameters()).device,
            )
            dummy_user_ui = torch.randn_like(dummy_state)
            dummy_item_ui = torch.randn_like(dummy_state)

            current_action = self.policy_net(dummy_user_ui, dummy_item_ui, dummy_state)
            target_action = current_action + avg_reward * 0.01
            policy_loss = F.mse_loss(current_action, target_action)

            current_value = self.value_net(dummy_state).mean()
            value_loss = F.mse_loss(current_value, target_value)

            total_loss = policy_loss + self.config.vf_coef * value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.policy_net.parameters()) + list(self.value_net.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()

        if len(self.buffer["policy_losses"]) >= self.max_scalar_buffer and self.buffer["policy_losses"]:
            self.buffer["policy_losses"].pop(0)
        self.buffer["policy_losses"].append(policy_loss.item())

        if len(self.buffer["value_losses"]) >= self.max_scalar_buffer and self.buffer["value_losses"]:
            self.buffer["value_losses"].pop(0)
        self.buffer["value_losses"].append(value_loss.item())

        self.clear_buffer()
        return policy_loss.item(), value_loss.item()