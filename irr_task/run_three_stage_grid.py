import ast
import copy
import os
import re
import shutil
from itertools import product

import numpy as np
import pandas as pd
import seaborn as sns
from chunk_memo import ChunkMemo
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
        "lines.linewidth": .8,
        'xtick.major.width': .3,
        'ytick.major.width': .3,
        'xtick.minor.width': .1,
        'ytick.minor.width': .1,
        # "axes.labelsize": 16,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        # "text.usetex": True,
    }
)

# EXT = ".svg"
EXT = ".pdf"

label_maps_base = {'mem_capacity': r'$m$', 'tree_depth': r'$d$', 'rew': r'$r$'}

def df_replace_rules(vals):
    vals = vals.copy()
    for k, val in enumerate(vals):
        if 'maxempower' in val:
            vals[k] = 'MAXREACH'
        elif 'dynamic-programming' in val:
            vals[k] = 'MB (full knowledge)'
        elif 'model-free' in val:
            vals[k] = 'pure MF'
        elif 'maxreward' in val:
            vals[k] = 'MAXREWARD'
        elif 'strat' in val:
            vals[k] = 'strategy'
        elif val in label_maps_base:
            vals[k] = label_maps_base[val]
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


def make_int_avg_dfs(df, intervals, yvar="rew"):
    cols_extra = list(df.columns.drop(["seed", yvar, "episode"]))
    df = df.groupby(["episode"] + cols_extra, as_index=False)[
        yvar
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

def filter_args_to_run_params(args_dict, remove_list=False):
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
    args_params = copy.deepcopy(args_dict)
    for key in not_params:
        if key in args_params:
            del args_params[key]
    if remove_list:
        for key in list(args_params.keys()):
            if key.endswith("_list"):
                del args_params[key]

    return args_params

def filter_args_to_fig_params(args_dict, remove_list=False):
    fig_params_dict = {}
    fig_keys = {"df_var"}
    for key in args_dict:
        if 'fig' in key or 'plot' in key:
            fig_keys.add(key)
    for key in fig_keys:
        fig_params_dict[key] = copy.deepcopy(args_dict[key])
    if remove_list:
        for key in fig_keys:
            if key.endswith("_list"):
                del fig_params_dict[key]

    return fig_params_dict

def get_axis_vals(args_params, S):
    list_keys = {x for x in args_params if x.endswith("_list")}
    list_keys_parsed = {
        key[:-5]: _parse_list(args_params[key])
        for key in list_keys
        if args_params[key] is not None
    }
    axis_vals = list_keys_parsed.copy()
    axis_vals["seed"] = list(range(S))

    return axis_vals

def get_list_dict(args):
    list_keys = {x for x in args if x.endswith("_list")}
    list_keys_parsed = {
        key[:-5]: _parse_list(args[key])
        for key in list_keys
        if args[key] is not None
    }
    return list_keys_parsed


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
    K_switch = out_params[0]["K_switch"]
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
    for out, out_param  in zip(outputs, out_params):
        policies = [util.nested_dict_to_flat_dict(p) for p in out["policy"]]
        policies = util.list_of_dicts_to_dict_of_lists(policies, to_numpy=True)
        keys = policies.keys()
        all_policy_states.update(keys)
        all_policies.append(policies)
        policy_states.append(list(keys))
        depth = out_param['tree_depth']
        if depth == 2:
            states = ['S1', 'S2', 'G1', 'G4']
        elif depth == 3:
            states = ['S1', 'S2', 'S3', 'S6', 'G1', 'G8']
        else:
            raise ValueError("Unsupported tree depth")
        prob_states.append(states)
        all_prob_states.update(states)
        all_depths.add(depth)
        depths.append(depth)
    # for key in all_policy_states:
    #     out_lists[key] = np.empty(length, dtype='<U8')
    for key in all_prob_states:
        out_lists[key] = np.empty(length, dtype=np.float32)
        out_lists[key+'_occ'] = np.empty(length, dtype=bool)
    cnt = 0
    for k, (out, out_param) in enumerate(zip(outputs, out_params)):
        idx = slice(cnt * K, (cnt + 1) * K)
        # ps = out_param["ps"]
        # td = out_param["tree_depth"]
        # rewards = {"G1": out_param["r1"], "G2": out_param["r2"]} # Assumes phase 1
        # tree_spec = util.make_tree_spec(td, ps[:td], rewards)
        # states = list(tree_spec.transitions.keys()) + list(tree_spec.terminal_rewards.keys())
        # p_keys = list(util.nested_dict_to_flat_dict(tree_spec.transitions).keys())
        # out_list = {}
        for key in out_param_keys:
            val = out_param[key]
            if key in maps:
                try:
                    val = maps[key][val]
                except KeyError:
                    breakpoint()
            out_lists[key][idx] = val
        out_lists["episode"][idx] = list(range(K))
        out_lists["rew"][idx] = out["rews"][:, -1]
        policies = all_policies[k]
        ps = out_param["ps"]
        depth = depths[k]

        # First compute phase one probs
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
        # idx = slice(cnt*K, cnt * K + K_switch)
        prev_prob = 1.0
        for k1, p_key in enumerate(p_keys):
            state_prob = prev_prob*(policies[p_key[0]]*ps[k1] + policies[p_key[1]]*(1-ps[k1]))
            out_lists[states[k1]][idx] = state_prob
            prev_prob = state_prob
        for k1, state in enumerate(states):
            out_lists[state+'_occ'][idx] = out['obs'][:, k1+1] == state

        # Next phase 2
        if depth == 2:
            p_keys = [["(S0, a1)", "(S0, a2)"], ["(S2, a1)", "(S2, a2)"]]
            states = ['S2', 'G4']
        elif depth == 3:
            p_keys = [
                ["(S0, a1)", "(S0, a2)"],
                ["(S2, a1)", "(S2, a2)"],
                ["(S6, a1)", "(S6, a2)"],
            ]
            states = ['S2', 'S6', 'G8']
        else:
            raise ValueError("Unsupported tree depth")
        # idx = slice(cnt * K + K_switch, (cnt + 1) * K)
        prev_prob = 1.0
        for k1, p_key in enumerate(p_keys):
            state_prob = prev_prob*(policies[p_key[0]]*(1-ps[k1]) + policies[p_key[1]]*ps[k1])
            out_lists[states[k1]][idx] = state_prob
            prev_prob = state_prob
        for k1, state in enumerate(states):
            out_lists[state+'_occ'][idx] = out['obs'][:, k1+1] == state
            # state_probs.append(state_prob)
        # for key in all_policy_states:
        #     pass
        #     if key in policy_states[k]:
        #         out_lists[key][cnt * K : (cnt + 1) * K] = policies[key]
        #     else:
        #         out_lists[key][cnt * K : (cnt + 1) * K] = np.nan
        cnt += 1
    df = pd.DataFrame(out_lists)
    for key in out_param_keys:
        if key in inv_maps:
            df[key] = df[key].map(inv_maps[key])
    return df


def rew_over_episode_plots(ax, df, fighue, hue_order, figstyle, style_order, k_switch, path, legend, y_axis_label=r"$r$", y_vars=["rew", "rew"], save=True, errorbar=None):
    if isinstance(y_vars, str):
        y_vars = [y_vars, y_vars]
    elif len(y_vars) == 1:
        y_vars = [y_vars[0], y_vars[0]]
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
        y=y_vars[0],
        hue=fighue,
        hue_order=hue_order,
        style_order=style_order,
        style=figstyle,
        palette="colorblind",
        errorbar=errorbar,
    )
    handles, labels = ax.get_legend_handles_labels()
    df1 = df[df["episode"] >= k_switch]
    sns.lineplot(
        ax=ax,
        data=df1,
        x="episode",
        y=y_vars[1],
        hue=fighue,
        palette="colorblind",
        hue_order=hue_order,
        style_order=style_order,
        style=figstyle,
        errorbar=errorbar,
    )
    ax.set_ylabel(y_axis_label)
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
        # ax.set_title(filename)
        # ax.figure.savefig(path + EXT, bbox_inches="tight")
        pdf_dir = os.path.join(directory, 'pdf')
        os.makedirs(pdf_dir, exist_ok=True)
        pdf_path = os.path.join(pdf_dir, filename + '.pdf')
        ax.figure.savefig(pdf_path, bbox_inches="tight")
        svg_dir = os.path.join(directory, 'svg')
        os.makedirs(svg_dir, exist_ok=True)
        svg_path = os.path.join(svg_dir, filename + '.svg')
        ax.figure.savefig(svg_path, bbox_inches="tight")
    for handle in handles:
        handle.set_linewidth(1.4)

    fig_legend = plt.figure(figsize=(0.1, 0.04))
    fig_legend.legend(
        handles=handles,
        labels=labels,
        loc="center",
        frameon=True,
        title=fighue,
    )
    fig_legend.tight_layout()

    legend_dir = os.path.join(directory, "legends")
    legend_path = os.path.join(legend_dir, filename)
    os.makedirs(legend_dir, exist_ok=True)
    fig_legend.savefig(legend_path + '.pdf', bbox_inches="tight")
    fig_legend.savefig(legend_path + '.svg', bbox_inches="tight")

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
    # breakpoint()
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

def build_fig_iter_dict(fig_it_list, axis_vals, list_keys, params, args):
    fig_it_dict = {}

    for key in fig_it_list:
        if key in axis_vals:
            fig_it_dict[key] = axis_vals[key]
        elif key in list_keys:
            fig_it_dict[key] = list_keys[key]
        elif key in params:
            fig_it_dict[key] = [params[key]]
        elif key in args:
            fig_it_dict[key] = [args[key]]

    return fig_it_dict


def build_figure(fig_it_list, fig_it_dict, grid):
    fig_it_keys, fig_it_combos = dict_combinations(fig_it_dict)

    if len(fig_it_list) != 2:
        grid = False

    if not grid:
        axes = [plt.subplots(figsize=(1.8, 1.2))[1] for _ in fig_it_combos]
        return axes[0].figure, axes, fig_it_keys, fig_it_combos, grid

    row_key, col_key = fig_it_list
    row_key_fig, col_key_fig = df_replace_rules(fig_it_list)

    total_width = 5.5
    aspect = 1.4
    width = total_width / len(fig_it_dict[col_key])
    height = width / aspect

    fig = sns.FacetGrid(
        data=pd.DataFrame({col_key_fig: None, row_key_fig: None}, index=[0]),
        col=col_key_fig,
        col_order=fig_it_dict[col_key],
        row=row_key_fig,
        row_order=fig_it_dict[row_key],
        sharex=True,
        sharey="row",
        height=height,
        aspect=aspect,
        despine=True,
        margin_titles=True,
        gridspec_kws={"wspace": 0.1, "hspace": 0.1},
    )

    return fig, fig.axes.flat, fig_it_keys, fig_it_combos, grid


def get_legend_values(fighue, figstyle, list_keys, args, yvars, label_rules):
    hue_vals = list_keys.get(fighue, []) if fighue else []

    if figstyle in list_keys:
        style_vals = list_keys[figstyle]
    elif figstyle in args:
        style_vals = [args[figstyle]]
    else:
        style_vals = []

    if not label_rules:
        return hue_vals.copy(), style_vals.copy(), yvars.copy()

    return df_replace_rules(hue_vals), df_replace_rules(style_vals), df_replace_rules(yvars)


def apply_fig_combo(fig_combo_keys, fig_combo, axis_vals, params):
    axis_vals = copy.deepcopy(axis_vals)
    params = copy.deepcopy(params)

    for key, value in zip(fig_combo_keys, fig_combo):
        if key in axis_vals:
            axis_vals[key] = [value]
        elif key in params:
            params[key] = value

    return axis_vals, params


def save_grid_figure(fig, axes, plot_root):
    handles, labels = axes[0].get_legend_handles_labels()

    fig.figure.legend(
        handles=handles,
        labels=labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        borderaxespad=0,
    )

    pdf_path = os.path.join(plot_root, "pdf")
    os.makedirs(pdf_path, exist_ok=True)

    fig.savefig(os.path.join(pdf_path, "rews_over_eps" + EXT), bbox_inches="tight")
    fig.savefig(os.path.join(pdf_path, "rews_over_eps.pdf"), bbox_inches="tight")

# def get_saved_df(args_dict):
def main(argv=None):
    args = parse_args.parse_args(argv=argv)
    args = vars(args)


    if args["memory_clear"]:
        shutil.rmtree(args["cache_root"], ignore_errors=True)

    # list_dict2, params2, axis_vals2, cache_chunk_spec2, fig_it_list2 = prep_args(args)
    args_params = filter_args_to_run_params(args)
    axis_vals = get_axis_vals(args_params, args["S"])
    list_dict = get_list_dict(args)
    fig_it_list = list_dict['fig_it_param'].copy()
    del list_dict['fig_it_param']
    params = filter_args_to_run_params(args_params.copy(), remove_list=True)
    params["ps"] = _parse_list(args_params["ps"])
    for key in axis_vals:
        if key in params:
            del params[key]

    fig_params = filter_args_to_fig_params(args)

    seed_chunk_size = max(1, min(200, args["S"]))
    cache_chunk_spec = {}
    for key in axis_vals:
        cache_chunk_spec[key] = 1
    cache_chunk_spec["seed"] = seed_chunk_size

    fighue = args["fig_hue"]
    figstyle = args["fig_style"]
    fig_type = args["fig_type"]
    y_string = args["fig_yvar"]
    fig_prefix = args["fig_prefix"]
    yvars = _parse_list(y_string)
    errorbar = args["fig_errorbar"]
    if errorbar == "":
        errorbar = None

    fig_params_df = {}
    if figstyle is not None:
        fig_params_df[figstyle] = fig_params.get(figstyle, None)
    if fighue is not None:
        fig_params_df[fighue] = fig_params.get(fighue, None)
    fig_params_df["fig_normalize_rew"] = fig_params["fig_normalize_rew"]
    fig_params_df["df_var"] = fig_params["df_var"]
    fig_params_df["fig_avg_over_seeds"] = fig_params["fig_avg_over_seeds"]

    memo = ChunkMemo(
        root="cache/plot_cache",
        axis_values={},
        chunk_spec={},
    )

    map_fn = tsmd._serial_map_fn
    sim_and_make_df_wrapped = memo.cache(map_fn=map_fn, max_workers=1, streaming=False)(sim_and_make_df)

    plot_root = os.path.join("figs", "three_stage_grid")

    fighue_fig = df_replace_rules([fighue])[0] if fighue else None
    figstyle_fig = df_replace_rules([figstyle])[0] if figstyle else None

    fig_it_dict = build_fig_iter_dict(
        fig_it_list,
        axis_vals,
        list_dict,
        params,
        args,
    )

    fig, axes, fig_combo_keys, fig_combos, grid = build_figure(
        fig_it_list,
        fig_it_dict,
        args["fig_grid"],
    )

    hue_vals, style_vals, yvars = get_legend_values(
        fighue,
        figstyle,
        list_dict,
        args,
        yvars,
        args["fig_label_rules"],
    )


    for idx, fig_combo in enumerate(fig_combos):
        axis_vals_fig, params_fig = apply_fig_combo(
            fig_combo_keys,
            fig_combo,
            axis_vals,
            params,
        )

        df = sim_and_make_df_wrapped(
            args_params,
            fig_params_df,
            args["S"],
            list_dict,
            cache_chunk_spec,
            args["workers"],
            args["cache_root"],
            fig_combo_keys,
            fig_combo,
            fighue,
            figstyle,
        )[0][0]

        df = format_df(
            df,
            args,
            fighue,
            figstyle,
            fighue_fig,
            figstyle_fig,
        )

        fig_label = combo_to_label(fig_combo_keys, fig_combo)

        if fig_type == "rew_over_eps":
            figname = f"{fig_prefix}{y_string}_over_eps_{fig_label}"
            path = os.path.join(plot_root, figname)

            rew_over_episode_plots(
                axes[idx],
                df,
                fighue_fig,
                hue_vals,
                figstyle_fig,
                style_vals,
                args["K_switch"],
                path,
                args["fig_legend"],
                y_vars=yvars,
                y_axis_label=args["fig_y_axis_label"],
                save=not grid,
                errorbar=errorbar,
            )

    if grid:
        save_grid_figure(fig, axes, plot_root)



def sim_and_make_df(args_params, fig_params, S, list_dict, cache_chunk_spec, workers, cache_root, fig_combo_keys, fig_combo, fighue, figstyle):
    axis_vals = get_axis_vals(args_params, S)
    params = filter_args_to_run_params(args_params, remove_list=True)
    params["ps"] = _parse_list(args_params["ps"])
    for key in axis_vals:
        if key in params:
            del params[key]
    # list_keys_parsed, params, axis_vals, cache_chunk_spec, fig_it_list = prep_args(args_dict)
    axis_vals, params = apply_fig_combo(
        fig_combo_keys,
        fig_combo,
        axis_vals,
        params,
    )

    fig_hue_vals = []
    if fighue is not None and fighue in list_dict:
        fig_hue_vals = list_dict[fighue]  # TODO: rename
    fig_hue_vals = []
    if fighue is not None:
        if fighue in list_dict:
            fig_hue_vals = list_dict[fighue]  # TODO: rename
        elif fighue in fig_params:
            fig_hue_vals = [fig_params[fighue]]
    fig_style_vals = []
    if figstyle is not None:
        if figstyle in list_dict:
            fig_style_vals = list_dict[figstyle]  # TODO: rename
        elif figstyle in fig_params:
            fig_style_vals = [fig_params[figstyle]]

    output_extra = args_params["output_extra"]
    normalize_reward = fig_params["fig_normalize_rew"]

    exec_fn_wrapped = tsmd.make_memoized_fn(
        exec_seed_point,
        axis_vals,
        cache_chunk_spec,
        workers,
        cache_root,
    )


    # df_tot = pd.DataFrame()

    outputs, out_params = tsmd.run_split(exec_fn_wrapped, params, axis_vals)
    maps = {}
    inv_maps = {}
    fig_keys_full = [fighue, figstyle, fig_params['df_var']]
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
                # val = df_replace_rules([val])[0]
                maps[key][val] = k
                inv_maps[key][k] = val

    if output_extra:
        df = make_df_policy(outputs, out_params, fig_keys, maps)
    else:
        df = make_df(outputs, out_params, fig_keys, maps)

    not_yvars = ['seed', 'episode', fighue, figstyle]
    y_vars = [c for c in df.columns if c not in not_yvars]
    if fig_params["fig_avg_over_seeds"]:
        # TODO: make more robust, especially $r$
        df = avg_df_over_vars(df, avg_var="seed", y_vars=y_vars)
    if normalize_reward:
        df = normalize_df(df)

    return df

def format_df(df, args_dict, fighue, figstyle, fighue_fig, figstyle_fig):
    y_string = args_dict["fig_yvar"]
    yvars = _parse_list(y_string)
    list_keys_parsed, params, axis_vals, cache_chunk_spec, fig_it_list = prep_args(args_dict)

    label_rules = args_dict["fig_label_rules"]

    fig_hue_vals = []
    if fighue is not None and fighue in list_keys_parsed:
        fig_hue_vals = list_keys_parsed[fighue]  # TODO: rename
    fig_style_vals = []
    if figstyle is not None:
        if figstyle in list_keys_parsed:
            fig_style_vals = list_keys_parsed[figstyle]  # TODO: rename
        elif figstyle in args_dict:
            fig_style_vals = [args_dict[figstyle]]

    maps = {}
    inv_maps = {}
    fig_keys_full = [fighue, figstyle, args_dict['df_var']]
    fig_vals_full = {fighue: fig_hue_vals, figstyle: fig_style_vals}
    fig_keys = [key for key in fig_keys_full if key is not None and key in args_dict]
    fig_dict = {key: fig_vals_full[key] for key in [fighue, figstyle] if key is not None and key in args_dict}
    # TODO: map for df_var? (need values to be passed)
    for key, vals in fig_dict.items():
        # TODO: be more robust than first item
        if type(vals[0]) in [str, float] and key in fig_vals_full:
            maps[key] = {}
            inv_maps[key] = {}
            for k, val in enumerate(vals):
                # val = df_replace_rules([val])[0]
                maps[key][val] = k
                inv_maps[key][k] = val

    # df_orig = df.copy()
    new_cols = df_replace_rules(list(df.columns))

    df.columns = new_cols
    yvars = df_replace_rules(yvars)

    # if normalize_reward:
    #     breakpoint()
    #     df["rew"] = df["rew"] / df["rew"].min() - 1
    #     breakpoint()
    # for ax, key in zip(fg.axes.flat, fig_it_list):
    # key = 
    # df_part = load_only_group(key)
    # sns.lineplot(data=df_part, x="x", y="y", hue="series", ax=ax, legend=False)
    # ax.set_title(key)

    legend_map = None
    new_hue_vals = fig_hue_vals.copy()
    new_style_vals = fig_style_vals.copy()
    if label_rules:
        legend_map = {}
        legend_map_hue = {}
        legend_map_style = {}
        new_hue_vals = df_replace_rules(fig_hue_vals)
        for k, val in enumerate(new_hue_vals):
            legend_map[fig_hue_vals[k]] = val
            legend_map_hue[fig_hue_vals[k]] = val
        new_style_vals = df_replace_rules(fig_style_vals)
        for k, val in enumerate(new_style_vals):
            legend_map[fig_style_vals[k]] = val
            legend_map_style[fig_style_vals[k]] = val

        if len(legend_map_hue) > 0:
            df[fighue_fig] = df[fighue_fig].replace(legend_map_hue)
        if len(legend_map_style) > 0:
            df[figstyle_fig] = df[figstyle_fig].replace(legend_map_style)

    return df


def interval_plot_df(df, ax, fighue_fig, new_hue_vals, K_switch, figit_label, grid, fig_type, y_string, figstyle_fig,
            new_style_vals, plot_root, legend, y_axis_label, yvars, legend_map, list_keys_parsed, df_var):

    ###### reward over episode plots #######################

    ###### interval plots #######################
    if fig_type == "intervals":
        intervals = list_keys_parsed['plot_interval']
        for key_idx, key in enumerate(fig_it_combo_keys):
            if key == 'plot_interval':
                intervals = [fig_it_combo[key_idx]]
        figname = f"avg_rews_{fig_it_label}"
        path = os.path.join(plot_root, figname)
        df_intervals = make_int_avg_dfs(df, intervals, yvars)
        intervals_plots(df_intervals, df_var, fighue_fig, new_hue_vals, figstyle_fig, new_style_vals, path, legend, legend_map, y_var=yvars)



def miscellanius_analysis():

    def data_correct(data, correct_data):
        ret_data = np.zeros_like(data)
        for k, datum in enumerate(data):
            if datum == correct_data:
                ret_data[k] = 1
        return ret_data

    if args_dict["output_extra"]:
        results = {}
        for fig_it_combo in fig_it_combos:
            results[fig_it_combo] = {}
            for hue_val in fig_hue_vals:
                results[fig_it_combo][hue_val] = {}
                for style_val in fig_style_vals:
                    params_k = copy.deepcopy(params)
                    axis_vals_k = copy.deepcopy(axis_vals)
                    for key_idx, key in enumerate(fig_it_combo_keys):
                        if key in axis_vals_k:
                            axis_vals_k[key] = [fig_it_combo[key_idx]]
                        elif key in params_k:
                            params_k[key] = fig_it_combo[key_idx]
                    axis_vals_k[fighue] = [hue_val]
                    axis_vals_k[figstyle] = [style_val]
                    # TODO: use tsmd.run_split
                    outputs, out_params = tsmd.run_split(exec_fn_wrapped, params_k, axis_vals_k)
                    outputs = util.list_of_dicts_to_dict_of_lists(outputs, to_numpy=True)
                    results[fig_it_combo][hue_val][style_val] = outputs
        key = list(results.keys())[0]
        a1 = results[key]['model-free'][4]
        breakpoint()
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
        breakpoint()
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

if __name__ == "__main__":
    main()
