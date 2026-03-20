# coding: utf-8
import os
import time
from dataclasses import asdict

import numpy as np
import shortuuid
import torch
import torch.autograd as autograd
import torch.nn.functional as F

from Params import args
from kamrec.configs.default_config import combine_args_into_config
from kamrec.configs.kamrec_dataset_config import load_kamrec_default_config
from kamrec.evaluation.ranking import evaluate_ranking_metrics
from kamrec.layers.kamrec_model import KAMRec, FusionPolicyConfig
from kamrec.layers.graph_encoder import GraphViewEncoder
from kamrec.layers.feature_projection import random_projection
from kamrec.load_data import load_data
from kamrec.losses import compute_infonce_bpr_loss, compute_l2_regularization
from kamrec.utils.data_loader_utils import create_tensors_dataloader
from kamrec.utils.random_utils import reset_seed


config = load_kamrec_default_config(args.dataset)
config = combine_args_into_config(config, args)

print(config)

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
reset_seed(args.seed)

embedding_size = config.embedding_size
device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

(
    train_user_item_edges,
    valid_user_item_edges,
    test_user_item_edges,
    train_user_items_dict,
    train_mask_user_items_dict,
    valid_user_items_dict,
    valid_mask_user_items_dict,
    test_user_items_dict,
    test_mask_user_items_dict,
    num_users,
    num_items,
    visual_features,
    text_features,
    user_interest_edges,
    item_category_edges,
    train_user_item_matrix,
) = load_data(args.dataset)

args.item = num_items
args.user = num_users

run_id = shortuuid.uuid()

result_dir = args.result_dir
if not os.path.exists(result_dir):
    os.makedirs(result_dir)

result_path = os.path.join(result_dir, f"{run_id}.json")
tmp_result_path = os.path.join(result_dir, f"{run_id}.json.tmp")

if config.use_rp:
    visual_features = random_projection(visual_features, text_features.size(-1))

num_train_user_item_edges = len(train_user_item_edges)
graph = GraphViewEncoder.build_sorted_homo_graph(
    train_user_item_edges,
    num_users=num_users,
    num_items=num_items
).to(device)

assert graph.num_edges() == num_train_user_item_edges * 2 + num_users + num_items

visual_features = visual_features.to(device)
text_features = text_features.to(device)

user_embeddings = np.random.randn(num_users, embedding_size) / np.sqrt(embedding_size)
user_embeddings = torch.tensor(
    user_embeddings,
    dtype=torch.float32,
    requires_grad=True,
    device=device
)

item_embeddings = np.random.randn(num_items, embedding_size) / np.sqrt(embedding_size)
item_embeddings = torch.tensor(
    item_embeddings,
    dtype=torch.float32,
    requires_grad=True,
    device=device
)

if args.method != "kamrec":
    raise ValueError(f"Unsupported method: {args.method}. This main.py only keeps the 'kamrec' branch.")

model = KAMRec(
    k_e=config.k_e,
    k_t=config.k_t,
    k_v=config.k_v,
    alpha=config.alpha,
    beta=config.beta,
    input_feat_drop_rate=config.input_feat_drop_rate,
    feat_drop_rate=config.feat_drop_rate,
    user_x_drop_rate=config.user_x_drop_rate,
    item_x_drop_rate=config.item_x_drop_rate,
    edge_drop_rate=config.edge_drop_rate,
    z_drop_rate=config.z_drop_rate,
    user_in_channels=config.embedding_size,
    item_v_in_channels=visual_features.size(-1),
    item_v_hidden_channels_list=[config.feat_hidden_units, embedding_size],
    item_t_in_channels=text_features.size(-1),
    item_t_hidden_channels_list=[config.feat_hidden_units, embedding_size],
    bn=config.bn,
    num_clusters=config.num_clusters,
    num_samples=config.num_samples,
    user_interest=user_interest_edges,
    item_category_edges=item_category_edges,
    train_user_item_matrix=train_user_item_matrix,
).to(device)


def forward_model(current_graph, return_all_outputs=False, a_indices=None, b_indices=None):
    if return_all_outputs:
        (
            final_node_embeddings,
            collaborative_view_embeddings,
            text_view_embeddings,
            visual_view_embeddings,
            encoded_text_features,
            encoded_visual_features,
            sampled_item_memory,
            visual_diffusion_loss,
            text_diffusion_loss,
            similarity_loss,
            cross_view_alignment_loss,
            fusion_alignment_loss,
            reward,
        ) = model(
            current_graph,
            user_embeddings,
            visual_features,
            text_features,
            item_embeddings=item_embeddings if config.use_item_emb else None,
            return_all=True,
            a_indices=a_indices,
            b_indices=b_indices,
        )
    else:
        final_node_embeddings = model(
            current_graph,
            user_embeddings,
            visual_features,
            text_features,
            item_embeddings=item_embeddings if config.use_item_emb else None,
            return_all=False,
            a_indices=a_indices,
            b_indices=b_indices,
        )

    user_final_embeddings = final_node_embeddings[:num_users]
    item_final_embeddings = final_node_embeddings[num_users:]

    if return_all_outputs:
        user_collaborative_embeddings = collaborative_view_embeddings[:num_users]
        item_collaborative_embeddings = collaborative_view_embeddings[num_users:]

        user_text_embeddings = text_view_embeddings[:num_users]
        item_text_embeddings = text_view_embeddings[num_users:]

        if visual_view_embeddings is not None:
            user_visual_embeddings = visual_view_embeddings[:num_users]
            item_visual_embeddings = visual_view_embeddings[num_users:]
        else:
            user_visual_embeddings = None
            item_visual_embeddings = None

        return (
            user_final_embeddings,
            item_final_embeddings,
            user_collaborative_embeddings,
            item_collaborative_embeddings,
            user_text_embeddings,
            item_text_embeddings,
            user_visual_embeddings,
            item_visual_embeddings,
            encoded_text_features,
            encoded_visual_features,
            sampled_item_memory,
            visual_diffusion_loss,
            text_diffusion_loss,
            similarity_loss,
            cross_view_alignment_loss,
            fusion_alignment_loss,
            reward,
        )

    return user_final_embeddings, item_final_embeddings


def evaluate_ranking(user_items_dict, mask_user_items_dict):
    model.eval()

    with torch.no_grad():
        user_final_embeddings, item_final_embeddings = forward_model(graph)

    user_final_embeddings = user_final_embeddings.detach().cpu().numpy()
    item_final_embeddings = item_final_embeddings.detach().cpu().numpy()

    ranking_results = evaluate_ranking_metrics(
        user_items_dict,
        mask_user_items_dict,
        user_final_embeddings,
        item_final_embeddings,
        k_list=[10, 20],
        metrics=["precision", "recall", "ndcg"],
    )

    return ranking_results


def decay_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        new_lr = param_group["lr"] * config.lr_decay
        if new_lr >= config.lr_decay_min:
            param_group["lr"] = new_lr


train_edge_dataloader = create_tensors_dataloader(
    torch.arange(len(train_user_item_edges)),
    torch.tensor(train_user_item_edges),
    batch_size=config.batch_size,
    shuffle=True,
)

optimizer = torch.optim.Adam(
    [user_embeddings, item_embeddings] + list(model.parameters()),
    lr=config.lr
)

early_stopping_metric = "recall@20"
best_validation_score = 0.0
best_validation_results = None
best_test_results = None
best_epoch = None

combined_config_dict = vars(args)
for key, value in asdict(config).items():
    combined_config_dict[key] = value

patience_count = 0
total_train_time = 0.0

run_log_dir = "run_logs"
run_log_filename = f"{args.dataset}.json"
run_log_filepath = os.path.join(run_log_dir, run_log_filename)

autograd.set_detect_anomaly(True)

fusion_policy_config = FusionPolicyConfig()
fusion_policy_update_freq = fusion_policy_config.rl_update_freq
fusion_policy_losses = []
fusion_value_losses = []

for epoch in range(1, config.num_epochs + 1):
    epoch_total_loss = 0.0
    epoch_ranking_loss = 0.0
    epoch_start_time = time.time()

    for _, batch_edges in train_edge_dataloader:
        a_indices = batch_edges[:, 0]
        b_indices = batch_edges[:, 1]

        model.train()

        with graph.local_scope():
            (
                user_final_embeddings,
                item_final_embeddings,
                user_collaborative_embeddings,
                item_collaborative_embeddings,
                user_text_embeddings,
                item_text_embeddings,
                user_visual_embeddings,
                item_visual_embeddings,
                encoded_text_features,
                encoded_visual_features,
                sampled_item_memory,
                visual_diffusion_loss,
                text_diffusion_loss,
                similarity_loss,
                cross_view_alignment_loss,
                fusion_alignment_loss,
                reward,
            ) = forward_model(
                graph,
                return_all_outputs=True,
                a_indices=a_indices,
                b_indices=b_indices,
            )

            ranking_losses = compute_infonce_bpr_loss(
                user_final_embeddings,
                item_final_embeddings,
                batch_edges,
                num_negative_samples=config.num_negs,
                reduction="none",
            )

            embedding_l2_loss = compute_l2_regularization(
                [user_final_embeddings, item_final_embeddings]
            )

            total_loss = (
                ranking_losses.sum()
                + embedding_l2_loss * config.l2_coef
                + args.diff_weight * (visual_diffusion_loss + text_diffusion_loss)
                + args.sim_reg * similarity_loss
                + args.trans_reg * cross_view_alignment_loss
                + args.trans_fusion_reg * fusion_alignment_loss
            )

            positive_user_embeddings = user_final_embeddings[batch_edges[:, 0]]
            positive_item_memory = sampled_item_memory[batch_edges[:, 1] + num_users]

            unsmoothed_logits = (
                positive_user_embeddings.unsqueeze(1)
                @ positive_item_memory.permute(0, 2, 1)
            ).squeeze(1)

            unsmoothed_loss = F.cross_entropy(
                unsmoothed_logits,
                torch.zeros([batch_edges.size(0)], dtype=torch.long, device=device),
                reduction="none",
            ).sum()

            total_loss = total_loss + args.unsmooth_reg * unsmoothed_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_total_loss += total_loss.item()
            epoch_ranking_loss += ranking_losses.mean().item()

    if epoch % fusion_policy_update_freq == 0:
        fusion_policy_loss, fusion_value_loss = model.ppo.update()
        if fusion_policy_loss > 0:
            fusion_policy_losses.append(fusion_policy_loss)
            fusion_value_losses.append(fusion_value_loss)
        model.ppo.clear_buffer()

    decay_learning_rate(optimizer)

    epoch_end_time = time.time()
    total_train_time += epoch_end_time - epoch_start_time

    print(
        "epoch = {}\ttotal_loss = {:.4f}\tranking_loss = {:.4f}\tl2_loss = {:.4f}\tupdated_lr = {:.4f}\tepoch_time = {:.4f}s\tpcount = {}\tdiff_loss = {}\tsim_loss = {}\ttrans_loss = {}\tfusion_loss = {}".format(
            epoch,
            total_loss.item(),
            ranking_losses.mean().item(),
            embedding_l2_loss.item(),
            optimizer.param_groups[0]["lr"],
            epoch_end_time - epoch_start_time,
            patience_count,
            (visual_diffusion_loss.mean() + text_diffusion_loss.mean()).item(),
            similarity_loss.item(),
            cross_view_alignment_loss.item(),
            fusion_alignment_loss.item(),
        )
    )

    if epoch % config.validation_freq == 0:
        print(f"\nEvaluation before epoch {epoch} ......")

        valid_results_dict = evaluate_ranking(
            valid_user_items_dict,
            valid_mask_user_items_dict
        )
        print("valid_results_dict = ", valid_results_dict)

        current_score = valid_results_dict[early_stopping_metric]

        if current_score > best_validation_score:
            test_results_dict = evaluate_ranking(
                test_user_items_dict,
                test_mask_user_items_dict
            )
            print("test_results_dict = ", test_results_dict)

            best_validation_score = current_score
            best_epoch = epoch
            best_validation_results = valid_results_dict
            best_test_results = test_results_dict

            print("updated best_test_results = ", best_test_results)
            patience_count = 0

        else:
            print("old best_test_results = ", best_test_results)
            patience_count += config.validation_freq

            if patience_count >= config.patience:
                print(f"Early stopping at epoch {epoch} ......")
                break