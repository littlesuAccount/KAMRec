import argparse

from kamrec.configs.default_config import add_arguments_by_config_class
from kamrec.configs.kamrec_default_config import KAMRecConfig


config_class = KAMRecConfig

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='baby', help='dataset name')
parser.add_argument('--method', type=str, default='kamrec')
parser.add_argument('--result_dir', type=str, default='results')
parser.add_argument('--seed', type=int, default=2026)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--dims', type=str, default='[1000]')
parser.add_argument('--d_emb_size', type=int, default=10)
parser.add_argument('--norm', type=bool, default=False)
parser.add_argument('--steps', type=int, default=200)
parser.add_argument('--noise_scale', type=float, default=0.1)
parser.add_argument('--noise_min', type=float, default=0.0001)
parser.add_argument('--noise_max', type=float, default=0.02)
parser.add_argument('--sampling_noise', type=bool, default=False)
parser.add_argument('--sampling_steps', type=int, default=0)
parser.add_argument('--temp', default=0.5, type=float)
parser.add_argument('--sim_reg', default=1e-2, type=float)
parser.add_argument('--trans_reg', default=1e-2, type=float)
parser.add_argument('--trans_fusion_reg', default=1e-2, type=float)
parser.add_argument('--rl_loss_reg', default=1e-2, type=float)
parser.add_argument('--unsmooth_reg', default=1.0, type=float)
parser.add_argument('--diff_weight', default=1.0, type=float)
parser.add_argument('--message_drop_rate', default=0.0, type=float)
parser.add_argument('--LGCN_layer', default=4, type=int)
parser.add_argument('--eps', default=0.1, type=float)
parser.add_argument('--edge_drop', default=0.1, type=float)
parser.add_argument('--res', default=0.1, type=float)
parser.add_argument('--res_mm', default=0.001, type=float)
parser.add_argument('--add_self_loops_overall_graph', default=True, type=bool)
parser.add_argument('--rl_reward_scale', type=float, default=14.0)
parser.add_argument('--rl_update_freq', type=int, default=10)
parser.add_argument('--rl_lr', type=float, default=5e-5)
parser = add_arguments_by_config_class(parser, config_class)

args = parser.parse_args()