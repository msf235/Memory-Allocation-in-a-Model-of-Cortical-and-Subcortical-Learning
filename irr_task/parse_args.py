import argparse
import os

default_cache_root = os.path.join("cache", "three_stage_markov_decision")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    # parser.add_argument("--p3-list", type=str, default=None)
    parser.add_argument("--mem-capacity-list", type=str, default=None)
    parser.add_argument("--mem-capacity", type=int, default="4")
    parser.add_argument("--cache-root", type=str, default=default_cache_root)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--S", type=int, default=200)
    parser.add_argument("--K", type=int, default=50)
    parser.add_argument("--K-switch", type=int, default=100)
    parser.add_argument("--r1", type=float, default=1)
    parser.add_argument("--r2", type=float, default=0)
    # parser.add_argument("--p1", type=float, default=0.7)
    # parser.add_argument("--p2", type=float, default=0.7)
    # parser.add_argument("--p3", type=float, default=1.0)
    parser.add_argument("--ps", type=str, default="0.7, 0.7, 1.0")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument( "--tree-depth", type=int, default=2)
    parser.add_argument( "--tree-depth-list", type=str, default=None)
    parser.add_argument("--pseudo-success-weight", type=float, default=0.0)
    parser.add_argument("--pseudo-fail-weight", type=float, default=0.0)
    parser.add_argument("--strat-list", type=str, default=None)
    parser.add_argument("--switch-strategy", type=str, default="reset-reward-learning")
    parser.add_argument("--output-extra", action="store_true", default=False)
    # parser.add_argument("--use-Qdiff", action="store_true", default=False)
    # parser.add_argument("--Qdiff-type", type=int, default=0)
    # parser.add_argument("--Qdiff-type-list", type=str, default=None)
    parser.add_argument("--memory-clear", action="store_true", default=False)
    parser.add_argument("--fig-name-vars", type=str, default="")
    parser.add_argument("--fig-type", type=str, default="")
    parser.add_argument("--df-var", type=str, default=None)
    interval_str = "(0, 200), (200, 250)"
    parser.add_argument("--plot-interval-list", type=str, default=interval_str)
    parser.add_argument(
        "--first-hit",
        type=int,
        default=0,
        help="First episodes are set according to a strategy.",
    )
    parser.add_argument(
        "--score-mode",
        type=str,
        default="discovered-leaf",
        choices=("discovered-leaf", "true-leaf", "root-distance"),
        help="Score function for transition prioritization (maxreward/maxempower).",
    )
    parser.add_argument(
        "--mb-q-step-size",
        type=float,
        default=1.0,
        help="Step size for incremental MB Q updates (0-1).",
    )
    parser.add_argument(
        "--hybrid-conservative-override",
        action="store_true",
        default=False,
        help="Only use MB Q when it exceeds MF by margin (hybrid strategies).",
    )
    parser.add_argument(
        "--hybrid-stitching",
        action="store_true",
        default=False,
        help="Fill partial MB backups with MF value mass (hybrid strategies).",
    )
    parser.add_argument(
        "--hybrid-override-margin",
        type=float,
        default=0.0,
        help="Confidence margin for MB override; larger is more conservative.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Step size for model-free.",
    )
    parser.add_argument(
        "--alpha-list",
        type=str,
        default=None,
        help="Step size for model-free.",
    )
    parser.add_argument(
        "--fig-hue",
        type=str,
        default="strat",
        help="",
    )
    parser.add_argument(
        "--fig-style",
        type=str,
        default=None,
        help="",
    )
    parser.add_argument(
        "--fig-it-param-list",
        type=str,
        default="mem_capacity",
        help="",
    )
    parser.add_argument("--fig-legend", action="store_true", default=False)
    parser.add_argument("--fig-label-rules", action="store_true", default=False)
    parser.add_argument("--fig-normalize-rew", action="store_true", default=False)
    parser.add_argument("--fig-grid", action="store_true", default=False)
    parser.add_argument("--fig-avg-over-seeds", action="store_true", default=False)
    parser.add_argument(
        "--fig-yvar",
        type=str,
        default="rew",
        help="",
    )
    parser.add_argument(
        "--fig-prefix",
        type=str,
        default="",
        help="",
    )
    parser.add_argument(
        "--fig-errorbar",
        type=str,
        default="",
        help="",
    )
    parser.add_argument(
        "--fig-y-axis-label",
        type=str,
        default="rew",
        help="",
    )
    parser.add_argument(
        "--fig-const-strat1",
        type=str,
        default="maxreward_q_score_type_qvalue_use_vvalue_for_rewarded",
        help="",
    )
    parser.add_argument(
        "--fig-const-strat2",
        type=str,
        default="maxempower_q_score_type_qvalue_use_vvalue_for_rewarded",
        help="",
    )
    parser.add_argument(
        "--fig-ll-beta",
        type=float,
        default=1.0,
        help="",
    )
    return parser.parse_args(argv)

# def parse_args_const(argv=None):
#     args1 = parse_args(argv)
#
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--fig-strat1",
#         type=str,
#         default="maxreward_q_score_type_qvalue_use_vvalue_for_rewarded",
#         help="",
#     )
#     parser.add_argument(
#         "--fig-strat2",
#         type=str,
#         default="maxempower_q_score_type_qvalue_use_vvalue_for_rewarded",
#         help="",
#     )
#     args2 = parser.parse_args()
#
#     merged_dict = {**vars(args1), **vars(args2)}
#     merged_args = argparse.Namespace(**merged_dict)
#
#     return merged_args
