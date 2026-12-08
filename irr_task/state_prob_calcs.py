import ast
import copy
import os
import random
import re
import shutil
import sys
import time
from itertools import product

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

import irr_task.three_stage_markov_decision as tsmd
from decomp_rl.data.types import TrajectoryWithRew
from irr_task import parse_args, util

sns.set_theme(context='paper', style='ticks', palette='colorblind')
# plt.style.use("science")
plt.rcParams.update(
    {
        # "legend.frameon": True,
        # "legend.facecolor": "white",
        # "legend.edgecolor": "0.8",
        # "legend.framealpha": 0.8,
        # "font.size": 18,
        "lines.linewidth": .2,
        'xtick.major.width': .3,
        'ytick.major.width': .3,
        'xtick.minor.width': .1,
        'ytick.minor.width': .1,
        # "axes.labelsize": 16,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
    }
)

# EXT = ".svg"
EXT = ".pdf"

label_maps = {'mem_capacity': r'$m$', 'tree_depth': r'$d$', 'rew': r'$r$'}

def apply_legend_rules(vals):
    vals = vals.copy()
    for k, val in enumerate(vals):
        if 'maxempower' in val:
            vals[k] = 'maxempower'
        if 'maxreward' in val:
            vals[k] = 'maxreward'
        elif val in label_maps:
            vals[k] = label_maps[val]
    return vals

def normalize_df(df):
    df_norm = df.copy()
    if 'tree_depth' in df.columns:
        tree_depths = df["tree_depth"].unique()
        for td in tree_depths:
            mask = df["tree_depth"] == td
            mask2 = df[mask]["episode"] == 0
            mask3 = df[mask]["episode"] == df[mask]["episode"].max()
            norm_val1 = df[mask][mask2]["rew"].mean()
            norm_val2 = df[mask][mask3]["rew"].mean()
            # df_norm.loc[mask, "rew"] = df.loc[mask, "rew"] / norm_val - 1
            df_norm.loc[mask, "rew"] = df.loc[mask, "rew"] / (norm_val2-norm_val1)
            new_ep_0_rew = df_norm[mask][mask2]['rew'].mean()
            df_norm.loc[mask, "rew"] = df_norm.loc[mask, "rew"] - new_ep_0_rew
    else:
        mask2 = df["episode"] == 0
        mask3 = df["episode"] == df["episode"].max()
        norm_val1 = df[mask2]["rew"].mean()
        norm_val2 = df[mask3]["rew"].mean()
        # df_norm.loc["rew"] = df.loc["rew"] / norm_val - 1
        df_norm.loc["rew"] = df.loc["rew"] / (norm_val2-norm_val1)
        new_ep_0_rew = df_norm[mask2]['rew'].mean()
        df_norm.loc["rew"] = df_norm.loc["rew"] - new_ep_0_rew


    return df_norm


def avg_df_over_vars(df, avg_var="seed", y_vars=("rew",)):
    if isinstance(y_vars, str):
        y_vars = [y_vars]
    y_vars = [x for x in y_vars if x in df.columns]
    # ensure y_vars is a list-like
    cols_extra = list(df.columns.drop([avg_var] + list(y_vars)))
    return df.groupby(cols_extra, as_index=False)[list(y_vars)].mean()


def make_int_avg_dfs(df, intervals):
    cols_extra = list(df.columns.drop(["seed", "rew", "episode"]))
    df = df.groupby(["episode"] + cols_extra, as_index=False)[
        "rew"
    ].mean()
    dfs = []
    for start, end in intervals:
        mask = (df["episode"] >= start) & (df["episode"] < end)
        int_avg_df = (
            df.loc[mask]
              .groupby(cols_extra, as_index=False)['rew']
              .mean()
        )
        int_avg_df['int_start'] = start
        int_avg_df['int_end'] = end
        int_avg_df['plot_interval'] = f"[{start}, {end}]"
        dfs.append(int_avg_df)

    df_intervals = pd.concat(dfs, ignore_index=True)
    return df_intervals


def _str_to_cast_fn(inp_str):
    if inp_str == "float":
        return float
    elif inp_str == "int":
        return int
    elif inp_str == "str":
        return str
    else:
        raise ValueError(f"Unsupported type for list parsing: {inp_str}")



def parse_str(inp_str):
    if inp_str.isnumeric():
        return int(inp_str)
    else:
        try:
            return float(inp_str)
        except ValueError:
            return inp_str


def _parse_list(value):
    if value is None:
        return []

    value = value.strip()

    # If it looks like structured data (tuples, lists, etc.), use literal_eval
    if any(c in value for c in "[]()"):
        try:
            parsed = ast.literal_eval(f"[{value}]")
            return list(parsed)
        except (ValueError, SyntaxError):
            pass  # fallback to simple parsing

    # Fallback: simple comma-separated values
    items = [v.strip() for v in value.split(",") if v.strip()]
    return [parse_str(v) for v in items]


def _plot_rew(
    rew_data, strat, ax, *, k_switch, k_total, label="", color="black", stack=False
):
    x2 = range(k_switch) if stack else range(k_switch, k_total)
    phase2_style = "--" if stack else None
    rew_mean = rew_data[:, :, -1].mean(0)
    rew_std = rew_data[:, :, -1].std(0)
    (line1,) = ax.plot(range(k_switch), rew_mean[:k_switch], label=label, color=color)
    (line2,) = ax.plot(x2, rew_mean[k_switch:], color=color, linestyle=phase2_style)
    return line1, line2


def make_legend(lines, keys):
    fig_legend = plt.figure()
    fig_legend.legend(
        handles=lines,
        labels=keys,
        loc="center",
        frameon=True,
    )
    fig_legend.tight_layout()
    return fig_legend


def exec_seed_point_run_fn(
    params,
    run_fn=None,
    **axis_val,
):
    run_params = copy.deepcopy(params)
    for key in axis_val:
        run_params[key] = axis_val[key]
    if run_fn is None:
        seed_data = tsmd.gather_for_params(**run_params)
    else:
        seed_data = tsmd.gather_for_params(**run_params, run_fn=run_fn)
    return seed_data, run_params


def exec_seed_point_run_fn2(
    params,
    run_fn=None,
    **axis_val,
):
    run_params = copy.deepcopy(params)
    for key in axis_val:
        run_params[key] = axis_val[key]
    trajs, extra = tsmd.run_with_general_episodes(**run_params, traj_gen_fn=run_fn)
    return trajs, extra


def exec_seed_point(
    params,
    **axis_val,
):
    run_params = copy.deepcopy(params)
    for key in axis_val:
        run_params[key] = axis_val[key]
    seed_data = tsmd.gather_for_params(run_params)
    return seed_data, run_params


def compute_reward_totals(episode_avged_rews, intervals):
    totals = {}
    # for output in outputs:

    rewards = episode_avged_rews[:, -1]
    for start, end, label in intervals:
        start_idx = min(max(start, 0), rewards.shape[0])
        end_idx = min(max(end, 0), rewards.shape[0])
        if end_idx < start_idx:
            start_idx, end_idx = end_idx, start_idx
        total = float(rewards[start_idx:end_idx].sum())
        totals[label] = total
    return totals


def prep_args(args_dict):
    not_params = {
        "memory_clear",
        "S",
        "workers",
        "cache_root",
        "df_var",
    }
    for key in args_dict:
        if 'fig' in key or 'plot' in key:
            not_params.add(key)
    not_params_list = not_params.copy()
    not_param_list_parsed = {
        item.replace("_list", "") for item in not_params_list if item.endswith("_list")
    }
    list_keys = {x for x in args_dict if x.endswith("_list") and not x.startswith("fig_it")}
    not_params.update(list_keys)

    print("[Grid] parsing lists")
    list_keys_parsed = {
        key[:-5]: _parse_list(args_dict[key])
        for key in list_keys
        if args_dict[key] is not None
    }
    not_params.update(list_keys_parsed)
    axis_vals = list_keys_parsed.copy()
    S = args_dict["S"]
    axis_vals["seed"] = list(range(S))
    # axis_vals["seed"] = list(range(21, S))

    params = copy.deepcopy(args_dict)
    for key in not_params:
        if key in params:
            del params[key]
    for key in not_param_list_parsed:
        if key in axis_vals:
            del axis_vals[key]
    params["ps"] = _parse_list(params["ps"])

    seed_chunk_size = max(1, min(200, args_dict["S"]))
    cache_chunk_spec = {}
    for key in axis_vals:
        cache_chunk_spec[key] = 1
    cache_chunk_spec["seed"] = seed_chunk_size

    fig_it_list = _parse_list(args_dict["fig_it_param_list"])

    return list_keys_parsed, params, axis_vals, cache_chunk_spec, fig_it_list

def dict_combinations(d):
    # Ensure a consistent key order if needed
    keys = list(d.keys())
    values = [d[k] for k in keys]
    combos = list(product(*values))
    return keys, combos

def combo_to_label(keys, combo, sep="_", kv_sep="="):
    parts = []
    for k, v in zip(keys, combo):
        v_str = str(v)
        v_str = v_str.replace(".", "p")
        # Sanitize remaining unsafe characters
        v_str = re.sub(r"[^A-Za-z0-9\-]+", "-", v_str)
        parts.append(f"{k}{kv_sep}{v_str}")
    return sep.join(parts)

def make_df(outputs, out_params, out_param_keys, maps):
    """Relatively efficient"""
    inv_maps = {}
    for key in maps:
        inv_maps[key] = {v: k for k, v in maps[key].items()}
    # TODO: deal with non-uniform K
    K = out_params[0]["K"]
    length = len(outputs) * K
    out_lists = {
        "seed": np.empty(length, dtype=np.int32),
        "episode": np.empty(length, dtype=np.int16),
        "rew": np.empty(length, np.float32),
    }
    for key in out_param_keys:
        out_lists[key] = np.empty(length, dtype=np.int8)
    out_param_keys = set(out_param_keys.copy() + ["seed"])
    cnt = 0
    for out, out_param in zip(outputs, out_params):
        for key in out_param_keys:
            val = out_param[key]
            if key in maps:
                try:
                    val = maps[key][val]
                except KeyError:
                    breakpoint()
            out_lists[key][cnt * K : (cnt + 1) * K] = val
        out_lists["episode"][cnt * K : (cnt + 1) * K] = list(range(K))
        out_lists["rew"][cnt * K : (cnt + 1) * K] = out["rews"][:, -1]
        cnt += 1
    df = pd.DataFrame(out_lists)
    for key in out_param_keys:
        if key in inv_maps:
            df[key] = df[key].map(inv_maps[key])
    return df

def make_df_policy(outputs, out_params, out_param_keys, maps):
    """Relatively efficient"""
    inv_maps = {}
    for key in maps:
        inv_maps[key] = {v: k for k, v in maps[key].items()}
    # TODO: deal with non-uniform K
    K = out_params[0]["K"]
    length = len(outputs) * K
    out_lists = {
        "seed": np.empty(length, dtype=np.int32),
        "episode": np.empty(length, dtype=np.int16),
        "rew": np.empty(length, np.float32),
        # "level": np.empty(length, dtype=np.int8)
        # "idx": np.arange(length),
    }
    for key in out_param_keys:
        out_lists[key] = np.empty(length, dtype=np.int8)
    out_param_keys = set(out_param_keys.copy() + ["seed"])
    all_policy_states = set()
    all_depths = set()
    depths = []
    all_prob_states = set()
    prob_states = []
    policy_states = []
    all_policies = []
    tic = time.time()
    for out, out_param  in zip(outputs, out_params):
        policies = [util.nested_dict_to_flat_dict(p) for p in out["policy"]]
        policies = util.list_of_dicts_to_dict_of_lists(policies, to_numpy=True)
        keys = policies.keys()
        all_policy_states.update(keys)
        all_policies.append(policies)
        policy_states.append(list(keys))
        depth = out_param['tree_depth']
        if depth == 2:
            states = ['S1', 'G1']
        elif depth == 3:
            states = ['S1', 'S3', 'G1']
        else:
            raise ValueError("Unsupported tree depth")
        prob_states.append(states)
        all_prob_states.update(states)
        all_depths.add(depth)
        depths.append(depth)
    for key in all_policy_states:
        out_lists[key] = np.empty(length, dtype='<U8')
    for key in all_prob_states:
        out_lists[key] = np.empty(length, dtype=np.float32)
        out_lists[key+'_occ'] = np.empty(length, dtype=bool)
    elapsed = time.time() - tic
    print(elapsed)
    cnt = 0
    tic = time.time()
    for k, (out, out_param) in enumerate(zip(outputs, out_params)):
        # out_list = {}
        for key in out_param_keys:
            val = out_param[key]
            if key in maps:
                try:
                    val = maps[key][val]
                except KeyError:
                    breakpoint()
            out_lists[key][cnt * K : (cnt + 1) * K] = val
        out_lists["episode"][cnt * K : (cnt + 1) * K] = list(range(K))
        out_lists["rew"][cnt * K : (cnt + 1) * K] = out["rews"][:, -1]
        policies = all_policies[k]
        ps = out_param["ps"]
        depth = depths[k]
        if depth == 2:
            p_keys = [["(S0, a1)", "(S0, a2)"], ["(S1, a1)", "(S1, a2)"]]
            states = ['S1', 'G1']
        elif depth == 3:
            p_keys = [
                ["(S0, a1)", "(S0, a2)"],
                ["(S1, a1)", "(S1, a2)"],
                ["(S3, a1)", "(S3, a2)"],
            ]
            states = ['S1', 'S3', 'G1']
        else:
            raise ValueError("Unsupported tree depth")
        prev_prob = 1.0
        for k1, p_key in enumerate(p_keys):
            state_prob = prev_prob*(policies[p_key[0]]*ps[k1] + policies[p_key[1]]*(1-ps[k1]))
            out_lists[states[k1]][cnt * K : (cnt + 1) * K] = state_prob
            prev_prob = state_prob
        for k1, state in enumerate(states):
            out_lists[state+'_occ'][cnt * K : (cnt + 1) * K] = out['obs'][:, k1+1] == state
            # state_probs.append(state_prob)
        for key in all_policy_states:
            pass
            if key in policy_states[k]:
                out_lists[key][cnt * K : (cnt + 1) * K] = policies[key]
            else:
                out_lists[key][cnt * K : (cnt + 1) * K] = np.nan
        cnt += 1
    elapsed = time.time() - tic
    print(elapsed)
    df = pd.DataFrame(out_lists)
    for key in out_param_keys:
        if key in inv_maps:
            df[key] = df[key].map(inv_maps[key])
    return df

def make_df_policy_old(outputs, out_params, out_param_keys, maps):
    """Very inefficient, but easy and flexible"""
    inv_maps = {}
    for key in maps:
        inv_maps[key] = {v: k for k, v in maps[key].items()}
    # TODO: deal with non-uniform K
    K = out_params[0]["K"]
    # length = len(outputs) * K
    # out_lists = {
    #     "seed": np.empty(length, dtype=np.int32),
    #     "episode": np.empty(length, dtype=np.int16),
    #     "rew": np.empty(length, np.float32),
    # }
    # for key in out_param_keys:
    #     out_lists[key] = np.empty(length, dtype=np.int8)
    out_param_keys = set(out_param_keys.copy() + ["seed"])
    # cnt = 0
    row_dicts = []
    rng = random.Random(0)
    for out, out_param in zip(outputs, out_params):
        row_dict = {}
        for k in range(K):
            for key in out_param_keys:
                val = out_param[key]
                if key in maps:
                    try:
                        val = maps[key][val]
                    except KeyError:
                        breakpoint()
                row_dict[key] = val
            row_dict["episode"] = k
            row_dict["rew"] = out["rews"][k, -1]
            # r1 = out_param["r1"]
            # r2 = out_param["r2"]
            # tree_depth = out_param["tree_depth"]
            # env = util.make_env_phase1(r1, r2, ps[:tree_depth], rng, tree_depth)
            # policy_base = util.cleanup_empty_inplace(base.get_uniform_tabular_policy(
            #     env.observation_space, env.action_space_map
            # ))
            policy = util.nested_dict_to_flat_dict(out["policy"][k])
            row_dict.update(policy)

            ps = out_param["ps"][:out_param["tree_depth"]]
            for k, p in enumerate(ps):
                row_dict[f"p{k+1}"] = p
            
            # row_dict["epsilon"] = out_param["epsilon"]

            row_dicts.append(row_dict.copy())

            # out_lists[key][cnt * K : (cnt + 1) * K] = val
        # out_lists["episode"][cnt * K : (cnt + 1) * K] = list(range(K))
        # out_lists["rew"][cnt * K : (cnt + 1) * K] = out["rews"][:, -1]

        # if cnt == 0: # I'm assuming 
        #     r1 = out_param["r1"]
        #     r2 = out_param["r2"]
        #     ps = out_param["ps"]
        #     tree_depth = out_param["tree_depth"]
        #     rng = random.Random(0)
        #     env = util.make_env_phase1(r1, r2, ps[:tree_depth], rng, tree_depth)
        #     policy = base.get_uniform_tabular_policy(
        #         env.observation_space, env.action_space_map
        #     )
        #     policy = util.nested_dict_to_flat_dict(policy)
        # out_policies_flat = [util.nested_dict_to_flat_dict(p) for p in out["policy"]]
        # breakpoint()
        # cnt += 1
    # df = pd.DataFrame(out_lists)
    df = pd.DataFrame(row_dicts)
    for key in out_param_keys:
        if key in inv_maps:
            df[key] = df[key].map(inv_maps[key])
    return df

def rew_over_episode_plots(ax, df, fighue, hue_order, figstyle, style_order, k_switch, path, legend, legend_map, y_var="rew", save=True):
    if len(hue_order) == 0:
        hue_order = None
    if len(style_order) == 0:
        style_order = None
    # fig, ax = plt.subplots(figsize=(10, 6))
    df1 = df[df["episode"] < k_switch]
    sns.lineplot(
        ax=ax,
        data=df1,
        x="episode",
        y=y_var,
        hue=fighue,
        hue_order=hue_order,
        style_order=style_order,
        style=figstyle,
        palette="colorblind",
        # errorbar="se",
        errorbar=None,
    )
    handles, labels = ax.get_legend_handles_labels()
    df1 = df[df["episode"] >= k_switch]
    sns.lineplot(
        ax=ax,
        data=df1,
        x="episode",
        y=y_var,
        hue=fighue,
        palette="colorblind",
        hue_order=hue_order,
        style_order=style_order,
        style=figstyle,
        # errorbar="se",
        errorbar=None,
    )
    # if legend_map is not None:
    #     for k, label in enumerate(labels):
    #         labels[k] = legend_map[label]
    ax.legend(handles, labels)
    # remove legend
    if not legend:
        ax.legend_.remove()

    directory = os.path.dirname(path)
    filename = os.path.basename(path)

    os.makedirs(directory, exist_ok=True)

    # fig.tight_layout()
    # breakpoint()

    if save:
        ax.set_title(filename)
        ax.figure.savefig(path + EXT, bbox_inches="tight")

    fig_legend = plt.figure()
    fig_legend.legend(
        handles=handles,
        labels=labels,
        loc="center",
        frameon=True,
    )
    fig_legend.tight_layout()

    legend_dir = os.path.join(directory, "legends")
    legend_path = os.path.join(legend_dir, filename + EXT)
    os.makedirs(legend_dir, exist_ok=True)
    fig_legend.savefig(legend_path, bbox_inches="tight")

    return handles, labels

def intervals_plots(df_intervals, x_var, fighue, fig_hue_vals, figstyle, fig_style_vals, path, legend, legend_map, y_var="rew"):

    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    filename = os.path.basename(path)
    legend_dir = os.path.join(directory, "legends")
    legend_path = os.path.join(legend_dir, filename + EXT)
    os.makedirs(legend_dir, exist_ok=True)

    fig, ax = plt.subplots()
    # TODO: figure out ordering
    sns.lineplot(ax=ax, data=df_intervals, x=x_var, y=y_var, hue=fighue, hue_order=fig_hue_vals,
                 style=figstyle, style_order=fig_style_vals, palette="colorblind")
    legend_path = os.path.join(legend_dir, filename + EXT)
    # lines = ax.get_lines()
    handles, labels = ax.get_legend_handles_labels()
    if legend_map is not None:
        for k, label in enumerate(labels):
            labels[k] = legend_map[label]
    # legend = make_legend(lines, fig_hue_vals)
    fig_legend = plt.figure()
    fig_legend.legend(
        handles=handles,
        labels=labels,
        loc="center",
        frameon=True,
    )
    fig_legend.tight_layout()
    fig_legend.savefig(legend_path, bbox_inches="tight")
    ax.legend(handles, labels)
    if not legend:
        ax.legend_.remove()
    fig.savefig(path + EXT, bbox_inches="tight")

def main(argv=None):

    args = parse_args.parse_args(argv=argv)
    args_dict = vars(args)
    list_keys_parsed, params, axis_vals, cache_chunk_spec, fig_it_list = prep_args(args_dict)
    if args_dict["memory_clear"]:
        shutil.rmtree(args_dict["cache_root"], ignore_errors=True)
    # outputs, run_params, exec_fn_memo = tsmd.run_parallel(
    #     exec_fn=exec_seed_point,
    #     axis_values=axis_vals,
    #     chunk_spec=cache_chunk_spec,
    #     params=params,
    #     max_workers=args_dict["workers"],
    #     cache_root=args_dict["cache_root"],
    # )
    fighue = args_dict["fig_hue"]
    figstyle = args_dict["fig_style"]
    # figit = args_dict["fig_it_param"]
    normalize_reward = args_dict["fig_normalize_rew"]
    yvar = args_dict["fig_yvar"]
    grid = args_dict["fig_grid"]
    fig_name_vars = _parse_list(args_dict["fig_name_vars"])
    fig_name_vars = [fn.replace("-", "_") for fn in fig_name_vars]
    fig_it_dict = {}
    for fig_it_key in fig_it_list:
        if fig_it_key in axis_vals:
            fig_it_dict[fig_it_key] = axis_vals[fig_it_key]
        elif fig_it_key in list_keys_parsed:
            fig_it_dict[fig_it_key] = list_keys_parsed[fig_it_key]
        elif fig_it_key in params:
            fig_it_dict[fig_it_key] = [params[fig_it_key]]
        elif fig_it_key in args_dict:
            fig_it_dict[fig_it_key] = [args_dict[fig_it_key]]
    # s = args_dict["plot_interval_list"]
    # intervals = ast.literal_eval(f"[{s}]")
    # if len(fig_it_dict) == 0:
    #     print("Need to deal with this case")
    #     breakpoint()
    legend = args_dict["fig_legend"]
    label_rules = args_dict["fig_label_rules"]

    fig_it_combo_keys, fig_it_combos = dict_combinations(fig_it_dict)
    fig_it_combo_keys_fig = apply_legend_rules(fig_it_combo_keys)

    fig_hue_vals = []
    if fighue is not None and fighue in list_keys_parsed:
        fig_hue_vals = list_keys_parsed[fighue]  # TODO: rename
    fig_style_vals = []
    if figstyle is not None:
        if figstyle in list_keys_parsed:
            fig_style_vals = list_keys_parsed[figstyle]  # TODO: rename
        elif figstyle in args_dict:
            fig_style_vals = [args_dict[figstyle]]
    # K = args_dict["K"]
    # K_switch = args_dict["K_switch"]
    # intervals = [(0, K_switch // 2), (0, K_switch), (K_switch, K_switch + (K-K_switch)//2)]

    # [(0, 200), (200, 250)]
    plot_root = os.path.join("figs", "three_stage_grid")
    os.makedirs(plot_root, exist_ok=True)

    if len(fig_it_list) != 2:
        grid = False
    keep_cols = [
        "seed",
        "episode",
        "rew",
        "strat",
        "S1",
        "S3",
        "G1",
        "S1_occ",
        "S3_occ",
        # "G1_occ",
    ]
    if grid:
        row_key, col_key = fig_it_list
        row_key_fig, col_key_fig = apply_legend_rules(fig_it_list)
        tot_width = 5.5
        width = tot_width / len(fig_it_dict[col_key])
        aspect = 1.4
        height = width/aspect
        fig = sns.FacetGrid(
                data=pd.DataFrame({col_key_fig: None, row_key_fig: None}, index=[0]),  # minimal scaffold
                col=col_key_fig,
                col_order=fig_it_dict[col_key],
                row=row_key_fig,
                row_order=fig_it_dict[row_key],
                sharex=True,
                sharey="row",
                # height=1.466666666,
                # aspect=1.25,
                height=height,
                aspect=aspect,
                despine=True,
                margin_titles=True,
                gridspec_kws={
                    "wspace": 0.1,  # horizontal gap
                    "hspace": 0.1,  # vertical gap
                },
            )
        axes = fig.axes.flat
    else:
        axes = [plt.subplots()[1] for _ in range(len(fig_it_combos))]
        fig = axes[0].figure

    exec_fn_wrapped = tsmd.make_memoized_fn(exec_seed_point, axis_vals, cache_chunk_spec, args_dict["workers"], args_dict["cache_root"])

    df_tot = pd.DataFrame()
    for k, fig_it_combo in enumerate(fig_it_combos):
        ax = axes[k]
        axis_vals_figit = copy.deepcopy(axis_vals)
        params_figit = copy.deepcopy(params)
        for key_idx, key in enumerate(fig_it_combo_keys):
            if key in axis_vals_figit:
                axis_vals_figit[key] = [fig_it_combo[key_idx]]
            elif key in params_figit:
                params_figit[key] = fig_it_combo[key_idx]
                # breakpoint()
            # else:
            #     print("Need to deal with this case")
            #     breakpoint()

        outputs, out_params = tsmd.run_split(exec_fn_wrapped, params_figit, axis_vals_figit)
        maps = {}
        inv_maps = {}
        fig_keys_full = [fighue, figstyle, args_dict['df_var']]
        fig_vals_full = {fighue: fig_hue_vals, figstyle: fig_style_vals}
        fig_keys = [key for key in fig_keys_full if key is not None and key in out_params[0]]
        fig_dict = {key: fig_vals_full[key] for key in [fighue, figstyle] if key is not None and key in out_params[0]}
        # TODO: map for df_var? (need values to be passed)
        for key, vals in fig_dict.items():
            # TODO: be more robust than first item
            if type(vals[0]) in [str, float] and key in fig_vals_full:
                maps[key] = {}
                inv_maps[key] = {}
                for k, val in enumerate(vals):
                    maps[key][val] = k
                    inv_maps[key][k] = val

        y_var = apply_legend_rules([yvar])[0]
        ep_var = apply_legend_rules(["episode"])[0]

        # TODO: add this back to df2 logic
        # df = make_df(outputs, out_params, fig_keys, maps)
        # new_cols = apply_legend_rules(list(df.columns))
        # df.columns = new_cols
        # if args_dict["fig_avg_over_seeds"]:
        #     df = avg_df_over_vars(df, avg_var="seed", y_vars=[y_var])
        # if normalize_reward:
        #     df = normalize_df(df)

        # outputs_flipped = util.list_of_dicts_to_dict_of_lists(outputs, True)
        df2 = make_df_policy(outputs, out_params, fig_keys, maps)
        drop_cols = [x for x in df2.columns if x not in keep_cols]
        df2_dropped = df2.drop(columns=drop_cols)
        df2_dropped_avg = avg_df_over_vars(df2_dropped, y_vars=["G1", "S1", "rew", "S1_occ", "S3", "S3_occ"])
        df = df2_dropped_avg
        # df2_avg = avg_df_over_vars(df2, y_vars=["G1", "S1", "rew"])

        # if normalize_reward:
        #     breakpoint()
        #     df["rew"] = df["rew"] / df["rew"].min() - 1
        #     breakpoint()
        # for ax, key in zip(fg.axes.flat, fig_it_list):
        # key = 
        # df_part = load_only_group(key)
        # sns.lineplot(data=df_part, x="x", y="y", hue="series", ax=ax, legend=False)
        # ax.set_title(key)

        fig_it_label = combo_to_label(fig_it_combo_keys, fig_it_combo)

        # TODO: consolidate this mapping stuff
        legend_map = None
        if label_rules:
            legend_map = {}
            legend_map_hue = {}
            legend_map_style = {}
            new_hue_vals = apply_legend_rules(fig_hue_vals)
            for k, val in enumerate(new_hue_vals):
                legend_map[fig_hue_vals[k]] = val
                legend_map_hue[fig_hue_vals[k]] = val
            new_style_vals = apply_legend_rules(fig_style_vals)
            for k, val in enumerate(new_style_vals):
                legend_map[fig_style_vals[k]] = val
                legend_map_style[fig_style_vals[k]] = val

            if len(legend_map_hue) > 0:
                df[fighue] = df[fighue].replace(legend_map_hue)
                # df2_dropped_avg[fighue] = df2_dropped_avg[fighue].replace(legend_map_hue)
            if len(legend_map_style) > 0:
                df[figstyle] = df[figstyle].replace(legend_map_style)
                # df2_dropped_avg[figstyle] = df2_dropped_avg[figstyle].replace(legend_map_style)
            
        for key_idx, key in enumerate(fig_it_combo_keys):
            if label_rules:
                key = apply_legend_rules([key])[0]
            df[key] = fig_it_combo[key_idx]
            # df2_dropped_avg[key] = fig_it_combo[key_idx]
        new_cols = apply_legend_rules(list(df2_dropped_avg.columns))
        # df2_dropped_avg.columns = new_cols

        df_tot = pd.concat([df_tot, df], ignore_index=True)
        # df_tot = pd.concat([df_tot, df2_dropped_avg], ignore_index=True)

        fig_hue_vals_mapped = [legend_map[val] for val in fig_hue_vals] if legend_map is not None else fig_hue_vals
        fig_style_vals_mapped = [legend_map[val] for val in fig_style_vals] if legend_map is not None else fig_style_vals

        ## 
        df_mf_est = df[df['episode']<200].copy()
        
        df_mf_est = df_mf_est.sort_values(["strat", "episode"]).copy()

        # Compute m_hat within each group
        df_mf_est["m_hat"] = (
            df_mf_est.groupby("strat")["S1"]
            .apply(lambda x: 1 + x.shift(1).fillna(0).cumsum())
            .reset_index(level=0, drop=True)
        )

        # Prepare output columns
        df_mf_est["m_nearest"] = np.nan
        df_mf_est["S1_at_m"] = np.nan

        # Do lookup per group
        for strat, sub_df in df_mf_est.groupby("strat"):
            idx = sub_df.index
            
            available_episodes = sub_df["episode"].to_numpy()
            s1_values = sub_df["S1"].to_numpy()
            m_hat_vals = sub_df["m_hat"].to_numpy()

            nearest_idx = np.abs(
                available_episodes[:, None] - m_hat_vals[None, :]
            ).argmin(axis=0)

            df_mf_est.loc[idx, "m_nearest"] = available_episodes[nearest_idx]
            df_mf_est.loc[idx, "S1_at_m"] = s1_values[nearest_idx]

        # Mean-field estimate
        df_mf_est["G1_mf_est"] = df_mf_est["S1"] * df_mf_est["S1_at_m"]

        # Error
        df_mf_est["G1_mf_error"] = df_mf_est["G1_mf_est"] - df_mf_est["G1"]

        category_cols = fig_keys
        cols_to_plot = ["G1", "G1_mf_est"]

        plot_df = df_mf_est[["episode"] + category_cols + cols_to_plot].melt(
            id_vars=["episode"] + category_cols,
            value_vars=cols_to_plot,
            var_name="series",
            value_name="prob"
        )

        plot_df["series"] = plot_df["series"].map({
            "G1": "Observed G1",
            "G1_mf_est": "Mean-field estimate"
        })

        fig, ax = plt.subplots()

        sns.lineplot(
            data=plot_df,
            x="episode",
            y="prob",
            style="series",
            hue="strat",
            linewidth=2,
            ax=ax
        )
        plt.show()

        from scipy.optimize import curve_fit

        group_col = "strat"          # change if needed
        episode_col = "episode"
        s1_col = "S1"
        s3_col = "G1"

        # If you already have fig_keys, this keeps your setup
        category_cols = fig_keys

        # -----------------------------
        # Sigmoid function
        # -----------------------------

        def sigmoid_episode(x, L, a, x0, b):
            return b + (L - b) / (1 + np.exp(-a * (x - x0)))

        # -----------------------------
        # Build dataframe with estimates
        # -----------------------------

        df_sigmoid_est = df[df['episode']<200].copy()
        df_sigmoid_est = df_sigmoid_est.sort_values([group_col, episode_col]).copy()

        # Estimate E[M_n | X_n = 1] within each group
        df_sigmoid_est["m_hat"] = (
            df_sigmoid_est
            .groupby(group_col)[s1_col]
            .apply(lambda x: 1 + x.shift(1).fillna(0).cumsum())
            .reset_index(level=0, drop=True)
        )

        df_sigmoid_est["S1_sigmoid_fit"] = np.nan
        df_sigmoid_est["S1_sigmoid_at_m"] = np.nan
        df_sigmoid_est["G1_mf_sigmoid_est"] = np.nan

        fit_params = {}

        for strat, sub_df in df_sigmoid_est.groupby(group_col):
            idx = sub_df.index

            x = sub_df[episode_col].to_numpy(dtype=float)
            y = sub_df[s1_col].to_numpy(dtype=float)
            m = sub_df["m_hat"].to_numpy(dtype=float)

            valid = np.isfinite(x) & np.isfinite(y)

            if valid.sum() < 4:
                fit_params[strat] = None
                continue

            x_fit = x[valid]
            y_fit = y[valid]

            p0 = [
                min(1.0, np.nanmax(y_fit)),     # L: upper asymptote
                0.1,                            # a: slope
                np.nanmedian(x_fit),            # x0: midpoint
                max(0.0, np.nanmin(y_fit))      # b: lower asymptote
            ]

            bounds = (
                [0.0, 0.0, np.nanmin(x_fit) - len(x_fit), 0.0],
                [1.0, np.inf, np.nanmax(x_fit) + len(x_fit), 1.0]
            )

            try:
                params, _ = curve_fit(
                    sigmoid_episode,
                    x_fit,
                    y_fit,
                    p0=p0,
                    bounds=bounds,
                    maxfev=10000
                )

                fit_params[strat] = params

                df_sigmoid_est.loc[idx, "S1_sigmoid_fit"] = sigmoid_episode(x, *params)
                df_sigmoid_est.loc[idx, "S1_sigmoid_at_m"] = sigmoid_episode(m, *params)

            except RuntimeError:
                fit_params[strat] = None

                # fallback: interpolation
                df_sigmoid_est.loc[idx, "S1_sigmoid_fit"] = np.interp(x, x_fit, y_fit)
                df_sigmoid_est.loc[idx, "S1_sigmoid_at_m"] = np.interp(m, x_fit, y_fit)

        # Mean-field sigmoid estimate for G1
        df_sigmoid_est["G1_mf_sigmoid_est"] = (
            df_sigmoid_est[s1_col] * df_sigmoid_est["S1_sigmoid_at_m"]
        )

        df_sigmoid_est["G1_mf_sigmoid_error"] = (
            df_sigmoid_est["G1_mf_sigmoid_est"] - df_sigmoid_est[s3_col]
        )

        # -----------------------------
        # Plot dataframe
        # -----------------------------

        plot_cols = [
            s1_col,
            "S1_sigmoid_fit",
            s3_col,
            "G1_mf_sigmoid_est"
        ]

        plot_df = df_sigmoid_est[
            [episode_col] + category_cols + plot_cols
        ].melt(
            id_vars=[episode_col] + category_cols,
            value_vars=plot_cols,
            var_name="series",
            value_name="value"
        )

        plot_df["panel"] = plot_df["series"].map({
            s1_col: "S1",
            "S1_sigmoid_fit": "S1",
            s3_col: "G1",
            "G1_mf_sigmoid_est": "G1"
        })

        plot_df["series_label"] = plot_df["series"].map({
            s1_col: "Observed S1",
            "S1_sigmoid_fit": "Sigmoid fit S1",
            s3_col: "Observed G1",
            "G1_mf_sigmoid_est": "Sigmoid MF estimate G1"
        })

        # Add fitted a value to S1 sigmoid legend label
        def add_a_label(row):
            if row["series"] != "S1_sigmoid_fit":
                return row["series_label"]

            strat = row[group_col]
            params = fit_params.get(strat)

            if params is None:
                return "Sigmoid fit S1 (fit failed)"

            a = params[1]
            return f"Sigmoid fit S1 (a={a:.3f})"

        plot_df["series_label"] = plot_df.apply(add_a_label, axis=1)

        # -----------------------------
        # Plot
        # -----------------------------

        g = sns.relplot(
            data=plot_df,
            x=episode_col,
            y="value",
            hue=group_col,
            style="series_label",
            col="panel",
            kind="line",
            linewidth=2,
            facet_kws={"sharey": False}
        )

        g.set_axis_labels("Episode", "Value")
        g.set_titles("{col_name}")

        plt.show()
        breakpoint()

        ###### reward over episode plots #######################
        if args_dict["fig_type"] == "rew_over_eps":
            figname = f"rews_over_eps_{fig_it_label}"
            path = os.path.join(plot_root, figname)
            handles, labels = rew_over_episode_plots(
                ax,
                df,
                # df2_dropped_avg,
                fighue,
                fig_hue_vals_mapped,
                figstyle,
                fig_style_vals_mapped,
                args_dict["K_switch"],
                path,
                legend,
                legend_map,
                y_var=y_var,
                save=not grid,
            )

        ###### interval plots #######################
        if args_dict["fig_type"] == "intervals":
            intervals = list_keys_parsed['plot_interval']
            for key_idx, key in enumerate(fig_it_combo_keys):
                if key == 'plot_interval':
                    intervals = [fig_it_combo[key_idx]]
            figname = f"avg_rews_{fig_it_label}"
            path = os.path.join(plot_root, figname)
            df_intervals = make_int_avg_dfs(df, intervals)
            intervals_plots(df_intervals, args_dict["df_var"], fighue, fig_hue_vals, figstyle, fig_style_vals, path, legend, legend_map, y_var=y_var)

    if grid:
        # fig.add_legend()
        fig.figure.legend(
            handles=handles,
            labels=labels,
            loc='center left',
            bbox_to_anchor=(1.0, 0.5),  # push legend to the right of the grid
            borderaxespad=0,
        )
        # fig.figure.set_size_inches(6.5, height)
        fig.savefig(os.path.join(plot_root, "rews_over_eps" + EXT), bbox_inches="tight")
        fig.savefig(os.path.join(plot_root, "rews_over_eps" + '.pdf'), bbox_inches="tight")

    # p1 = df_tot['p1']
    # p2 = df_tot['p2']
    # p_S1 = df_tot[('S0', 'a1')]*p1 + df_tot[('S0', 'a2')]*(1-p1)
    # dfmf = df_tot[df_tot["strat"]=="model-free"]
    # dfmf = df_tot[df_tot["strat"]=="maxreward"]
    # dfme = df_tot[df_tot["strat"]=="maxempower"]
    # dfmf_td2 = dfmf[dfmf[r'$d$']==2]
    # p_S1 = dfmf_td2[('S0', 'a1')]*p1 + dfmf_td2[('S0', 'a2')]*(1-p1)
    # p_G1 = p_S1 * (dfmf_td2[('S1', 'a1')]*p2 + dfmf_td2[('S1', 'a2')]*(1-p2))

    # sns.lineplot(data=dfmf, x="episode", y=r"$r$", hue=r"$m$")
    sys.exit()



    def data_correct(data, correct_data):
        ret_data = np.zeros_like(data)
        for k, datum in enumerate(data):
            if datum == correct_data:
                ret_data[k] = 1
        return ret_data

    if args_dict["output_extra"]:
        results = {}
        for fig_it_val in figit_vals:
            results[fig_it_val] = {}
            # params_figit = copy.deepcopy(params)
            # if figit_val is not None:
            #     params_figit[figit] = figit_val
            label = util.param_dict_to_str({fig_it_key: fig_it_val})
            params_figit = copy.deepcopy(params)
            # if figit_val is not None:
            #     params_figit[figit] = figit_val
            # params_figit[figit]
            for hue_val in fig_hue_vals:
                results[fig_it_val][hue_val] = {}
                for style_val in fig_style_vals:
                    axis_vals_k = copy.deepcopy(axis_vals)
                    axis_vals_k[fighue] = [hue_val]
                    axis_vals_k[fig_it_key] = [fig_it_val]
                    axis_vals_k[figstyle] = [style_val]
                    # TODO: use tsmd.run_split
                    out = util.split_strat_mem_params(params_figit, axis_vals_k)
                    mem_params, mem_sens_vals, non_mem_params, non_mem_sens_vals = out
                    if "strat" in mem_sens_vals and len(mem_sens_vals["strat"]) == 0:
                        outputs1 = []
                        outputs_and_params, _ = exec_fn_memo(
                            non_mem_params, **non_mem_sens_vals
                        )
                        outputs2, _ = zip(*outputs_and_params)
                    elif (
                        "strat" in non_mem_sens_vals
                        and len(non_mem_sens_vals["strat"]) == 0
                    ):
                        outputs2 = []
                        outputs_and_params, _ = exec_fn_memo(
                            mem_params, **mem_sens_vals
                        )
                        outputs1, _ = zip(*outputs_and_params)
                    else:
                        outputs1 = []
                        outputs2 = []
                    outputs = list(outputs1) + list(outputs2)
                    outputs = util.list_of_dicts_to_dict_of_lists(
                        outputs, to_numpy=True
                    )
                    results[fig_it_val][hue_val][style_val] = outputs
        key = list(results.keys())[0]
        # mr = results[key]["maxreward"]
        # me = results[key]["maxempower"]
        # mf = results[key]["model-free"]
        # tp = 50
        #
        # # print(mf.keys())
        # a1 = results[3]['maxreward_Qdiff']
        # a2 = results[key][
        #     "fixed_model_trans_S0.a1->S1_q_score_type_q_value_and_leaf_score"
        # ][1]
        # s = a1["policy"].shape
        # correct_policy = {"S0": {"a1": 0.9, "a2": 0.1}}
        # a1pc = policy_correct(a1["policy"].flatten(), correct_policy).reshape(s)
        # a2pc = policy_correct(a2["policy"].flatten(), correct_policy).reshape(s)
        # Get nonzero prob recorded transitions
        # a1 = results[3]["maxreward_Qdiff"]
        # a1 = results[3]["maxreward_q_score_type_mbqvalue"]
        # a1 = results[4]["maxreward_q_score_type_mbqvalue"]
        a1=results[4]['maxreward_q_score_type_qvalue_use_vvalue_for_rewarded'][3]
        # a1=results[4]['maxreward_q_score_type_mbqvalue'][3]
        a2=results[4]['maxempower_q_score_type_qvalue_use_vvalue_for_rewarded'][3]
        # a2=results[4]['maxempower_q_score_type_mbqvalue'][3]
        # correct_policy = {"S0": {"a1": 0.9, "a2": 0.1}}
        relevant_states = ['S0', 'S1', 'S3']
        a1_relevant = {}
        a2_relevant = {}
        for key in ["trans", "policy", "Qs", "Qns", "Vs"]:
            a1_relevant[key] = np.empty(a1[key].shape, dtype=object)
            a2_relevant[key] = np.empty(a2[key].shape, dtype=object)
            shape = a1[key].shape
            for k0 in range(shape[0]):
                for k1 in range(shape[1]):
                    a1_relevant[key][k0][k1] = {}
                    a2_relevant[key][k0][k1] = {}
                    for state in relevant_states:
                        if state in a1[key][k0][k1]:
                            a1_relevant[key][k0][k1][state] = a1[key][k0][k1][state]
                        if state in a2[key][k0][k1]:
                            a2_relevant[key][k0][k1][state] = a2[key][k0][k1][state]
        # correct_policy = {'S0': {'a1': 0.9, 'a2': 0.1},
        #                   'S1': {'a1': 0.9, 'a2': 0.1},
        #                   'S2': {'a1': 0.5, 'a2': 0.5},
        #                   'S3': {'a1': 0.9, 'a2': 0.1},
        #                   'S4': {'a1': 0.5, 'a2': 0.5},
        #                   'S5': {'a1': 0.5, 'a2': 0.5},
        #                   'S6': {'a1': 0.5, 'a2': 0.5}}
        correct_policy = {'S0': {'a1': 0.9, 'a2': 0.1},
                          'S1': {'a1': 0.9, 'a2': 0.1},
                          'S3': {'a1': 0.9, 'a2': 0.1},
                          }
        s = a1["policy"][:, :99].shape
        # empower_first_empower_trans = a2["trans"][empower_first][first_correct_1_idx[empower_first]]
        # a1pc = data_correct(a1["policy"][:,:99].ravel(), correct_policy).reshape(s)
        # a2pc = data_correct(a2["policy"][:,:99].ravel(), correct_policy).reshape(s)
        a1pc = data_correct(a1_relevant["policy"][:,:99].ravel(), correct_policy).reshape(s)
        a2pc = data_correct(a2_relevant["policy"][:,:99].ravel(), correct_policy).reshape(s)
        # breakpoint()

        nz = a1pc > 0
        # True where all entries from this column to the end are nonzero
        suffix_all_nz = np.flip(np.cumprod(np.flip(nz, axis=1), axis=1), axis=1).astype(bool)
        # earliest column where the suffix is all nonzero
        solved_reward_idx = suffix_all_nz.argmax(axis=1)
        has_solution_reward = suffix_all_nz.any(axis=1)

        nz = a2pc > 0
        # True where all entries from this column to the end are nonzero
        suffix_all_nz = np.flip(np.cumprod(np.flip(nz, axis=1), axis=1), axis=1).astype(bool)
        # earliest column where the suffix is all nonzero
        solved_empower_idx = suffix_all_nz.argmax(axis=1)
        has_solution_empower = suffix_all_nz.any(axis=1)

        has_solution_reward = np.max(a1pc, axis=1) > 0
        # solved_empower_idx = np.argmax(a2pc, axis=1)
        has_solution_empower = np.max(a2pc, axis=1) > 0
        empower_first = (solved_empower_idx < solved_reward_idx) * has_solution_empower
        empower_first_idx = np.where(empower_first)[0]
        reward_first = (solved_reward_idx < solved_empower_idx) * has_solution_reward
        reward_first_idx = np.where(reward_first)[0]
        d1 = {}
        d2 = {}
        relevant_states = ['S0', 'S1', 'S3']
        for key in ["trans", "policy", "Qs", "Qns"]:
            d1_tmp = a1[key][empower_first, solved_empower_idx[empower_first]]
            d2_tmp = a2[key][empower_first, solved_empower_idx[empower_first]]
            d1[key] = np.empty(d1_tmp.shape[0], dtype=object)
            d2[key] = np.empty(d2_tmp.shape[0], dtype=object)
            for k in range(d1_tmp.shape[0]):
                d1[key][k] = {}
                for state in relevant_states:
                    if state in d1_tmp[k]:
                        d1[key][k][state] = d1_tmp[k][state]
            for k in range(d2_tmp.shape[0]):
                d2[key][k] = {}
                for state in relevant_states:
                    if state in d2_tmp[k]:
                        d2[key][k][state] = d2_tmp[k][state]
            # for state in relevant_states:
            #     d1[key][state] = d1_tmp[state]
            #     d2[key][state] = d2_tmp[state]
        k = 7
        s_idx = empower_first_idx[k]
        k_idx = solved_empower_idx[s_idx]
        # tmp=np.where(a1['obs'][empower_first_idx[k], k_idx-3:k_idx+5, 3]=='G1')[0]
        a1_right_shifted = data_correct(a1_relevant['policy'][s_idx, k_idx:100], correct_policy)
        a1_wrong_idx = np.where(a1_right_shifted == 0)[0] + k_idx
        # print(a1['obs'][empower_first_idx[k], tmp])
        # print(a1['acts'][empower_first_idx[k], tmp])
        # print(a2_relevant['policy'][empower_first_idx[k], k_idx-1:k_idx+2])
        print("a1 policy")
        print(a1_relevant['policy'][s_idx, a1_wrong_idx[0]-2:a1_wrong_idx[0]+3])
        print("a1 trans")
        print(a1_relevant['trans'][s_idx, a1_wrong_idx[0]-2:a1_wrong_idx[0]+3])
        print("a1 Qs")
        print(a1_relevant['Qs'][s_idx, a1_wrong_idx[0]-2:a1_wrong_idx[0]+3])
        print("a2 Qs")
        print(a2_relevant['Qs'][s_idx, a1_wrong_idx[0]-2:a1_wrong_idx[0]+3])


        # a2pc = policy_correct(a2["policy"].flatten(), correct_policy).reshape(s)

        breakpoint()
        a1 = results[3]["maxreward"][4]
        trans_simple = a1["trans"].copy()
        for k1 in range(trans_simple.shape[0]):
            for k2 in range(trans_simple.shape[1]):
                tran = a1["trans"][k1, k2]
                # tran_simple = util.DefaultDictClean(lambda: util.DefaultDictClean(str))
                tran_list = []
                for key1 in tran:
                    for key2 in tran[key1]:
                        for key3 in tran[key1][key2]:
                            if tran[key1][key2][key3][0] > 0:
                                tran_list.append((key1, key2, key3))
                trans_simple[k1, k2] = set(tran_list)

        # trajs = util.make_trajs(a1["obs"][0], a1["acts"][0])
        # trajs = util.make_trajs(a1["obs"][1], a1["acts"][1])
        # trajs = util.make_trajs(a1["obs"][87], a1["acts"][87])
        # correct_policy = {"S0": {"a1": 0.9, "a2": 0.1}}
        episodes = util.make_episodes(a1["obs"][0], a1["acts"][0], a1["rews"][0])

        # def run_fn(*args, **kwargs):
        #     return tsmd.run_with_general_episodes(*args, **kwargs)

        # argv = copy.deepcopy(argv)
        # args_dict["cache_root"] = "cache/three_stage_markov_decision_episodes"
        # args_dict["workers"] = 1

        # argv.cache_root = 'cache/three_stage_markov_decision_episodes'
        args_dict["workers"] = 1

        # def exec_fn(params, **axis_val):
        #     return exec_seed_point_run_fn2(params, **axis_val)
        #
        # (
        #     outputs,
        #     run_params,
        #     args,
        #     list_keys_parsed,
        #     axis_vals,
        #     fig_name_vars,
        #     params,
        #     exec_fn_memo,
        # ) = get_output(args_dict, exec_fn)
        s = a1["obs"].shape
        trajs = np.empty(s[:2], dtype=object)
        for k0 in range(a1["obs"].shape[0]):
            for k1 in range(a1["obs"].shape[1]):
                traj = TrajectoryWithRew(
                    obs=a1["obs"][k0, k1],
                    acts=a1["acts"][k0, k1],
                    rews=a1["rews"][k0, k1],
                    infos=None,
                    terminal=True,
                )
                trajs[k0, k1] = traj
        # trajs = util.make_trajs(a1["obs"][0], a1["acts"][0])

        class DataRecord2d:
            def __init__(self, data):
                self.data = data
                self.cnt = 0

            def get_data(self, k0, k1):
                return self.data[k0, k1]

        trajs_record = DataRecord2d(trajs)

        def traj_gen_fn(seed=0, k=0, *args, **kwargs):
            return trajs_record.get_data(seed, k)

        # def run_fn(*args, **kwargs):
        #     return tsmd.run_with_general_episodes(
        #         *args, **kwargs, traj_gen_fn=traj_gen_fn
        #     )

        # argv.cache_root = 'cache/three_stage_markov_decision_episodes'
        def exec_fn(run_params, **axis_val):
            run_params = copy.deepcopy(run_params)
            for key in axis_val:
                run_params[key] = axis_val[key]
            trajs, extra = tsmd.run_with_general_episodes(
                **run_params, traj_gen_fn=traj_gen_fn
            )
            # return exec_seed_point_run_fn2(params, run_fn, **axis_val)

        axis_vals2 = copy.deepcopy(axis_vals)
        axis_vals2["strat"] = ["maxreward"]
        axis_vals2["mem_capacity"] = [3]
        outputs, run_params, exec_fn_memo = tsmd.run_parallel(
            exec_fn=exec_seed_point,
            axis_values=axis_vals2,
            chunk_spec=cache_chunk_spec,
            params=params,
            max_workers=1,
            cache_root="cache/three_stage_markov_decision_episodes",
        )
        # outputs = util.list_of_dicts_to_dict_of_lists(outputs, True)

        # (
        #     outputs,
        #     run_params,
        #     args,
        #     list_keys_parsed,
        #     axis_vals,
        #     fig_name_vars,
        #     params,
        #     exec_fn_memo,
        # ) = get_output(args_dict, exec_fn)
        breakpoint()


if __name__ == "__main__":
    main()
