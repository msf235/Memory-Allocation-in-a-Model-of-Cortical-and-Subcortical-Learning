import ast
import copy
import os
import re
import shutil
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
        "lines.linewidth": .6,
        'xtick.major.width': .3,
        'ytick.major.width': .3,
        'xtick.minor.width': .1,
        'ytick.minor.width': .1,
        # "axes.labelsize": 16,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        # "text.usetex": True,
    }
)

EXT = ".svg"
# EXT = ".pdf"

label_maps = {'mem_capacity': r'$m$', 'tree_depth': r'$d$', 'rew': r'$r$'}

def apply_legend_rules(vals):
    vals = vals.copy()
    for k, val in enumerate(vals):
        if 'maxempower' in val:
            vals[k] = 'MAXREACH'
        if 'dynamic-programming' in val:
            vals[k] = 'dynamic programming'
        if 'maxreward' in val:
            vals[k] = 'MAXREWARD'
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


# def avg_df_over_seeds(df, seed_var="seed", y_var="rew"):
#     cols_extra = list(df.columns.drop([seed_var, y_var]))
#     return df.groupby(cols_extra, as_index=False)[y_var].mean()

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

# def expand_data(varying_data, fixed_params):
#
#     ret_dict = {'data': varying_data}
#     n = len(varying_data)
#     for key, val in fixed_params.items():
#         ret_dict.update(key: [val]*n)

def expand_parameters(data_mat, fixed_params, columns=None, data_col_name='value'):
    # Normalize data_mat to a tuple of arrays
    if isinstance(data_mat, tuple):
        data_mats = tuple(np.asarray(x) for x in data_mat)
    else:
        data_mats = (np.asarray(data_mat),)

    # Normalize data_col_name to a tuple of strings
    if isinstance(data_col_name, str):
        data_col_name = (data_col_name,)
    else:
        data_col_name = tuple(data_col_name)

    if len(data_mats) != len(data_col_name):
        raise ValueError(
            f"Expected one data_col_name per data matrix, but got "
            f"{len(data_col_name)} names and {len(data_mats)} matrices."
        )

    # Validate shapes
    shapes = [x.shape for x in data_mats]

    if any(x.ndim != 2 for x in data_mats):
        raise ValueError("Each data matrix must be 2D with shape (m, n).")

    if len(set(shapes)) != 1:
        raise ValueError(
            f"All data matrices must have the same shape, but got {shapes}."
        )

    m, n = data_mats[0].shape

    # 1. Expand the matrices
    values = {
        name: mat.ravel()
        for name, mat in zip(data_col_name, data_mats)
    }

    df_X = pd.DataFrame({
        'seed': np.repeat(np.arange(m), n),
        'episode': np.tile(np.arange(n), m),
        **values
    })

    # 2. Expand metadata
    df_meta = pd.DataFrame(fixed_params, columns=columns)
    df_meta['seed'] = np.arange(m)

    df_meta_expanded = (
        df_meta
        .loc[df_meta.index.repeat(n)]
        .reset_index(drop=True)
    )

    # 3. Combine
    df = pd.concat(
        [
            df_X.reset_index(drop=True),
            df_meta_expanded.drop(columns='seed')
        ],
        axis=1
    )

    return df


# def expand_parameters(data_mat, fixed_params, columns=None, data_col_name='value'):
#
#     m, n = data_mat.shape
#
#     # 1. Expand the matrix
#     df_X = pd.DataFrame({
#         'seed': np.repeat(np.arange(m), n),
#         'episode': np.tile(np.arange(n), m),
#         data_col_name: data_mat.ravel()
#     })
#
#     # 2. Expand metadata
#     df_meta = pd.DataFrame(fixed_params, columns=columns)
#     df_meta['seed'] = np.arange(m)
#
#     # Repeat each row n times
#     df_meta_expanded = df_meta.loc[df_meta.index.repeat(n)].reset_index(drop=True)
#
#     # 3. Combine
#     df = pd.concat([df_X.reset_index(drop=True), df_meta_expanded.drop(columns='seed')], axis=1)
#     return df

    # S = len(data_mat)
    # cnt = 0
    # for k in range(S):
    #     K = p["K"]
    #     output[cnt * K : (cnt + 1) * K] = data_mat
    #     cnt += 1
    # for out, out_param in zip(outputs, out_params):

def make_df2(outputs, out_params, out_param_keys, maps={}):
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
        cnt += 1
    df = pd.DataFrame(out_lists)
    for key in out_param_keys:
        if key in inv_maps:
            df[key] = df[key].map(inv_maps[key])
    return df


def rew_over_episode_plots(ax, df, fighue, hue_order, figstyle, style_order, k_switch, path, legend, legend_map, y_var="rew", save=True, errorbar=None):
    if len(hue_order) == 0:
        hue_order = None
    if len(style_order) == 0:
        style_order = None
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
        errorbar=errorbar,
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
        errorbar=errorbar,
    )
    if legend_map is not None:
        for k, label in enumerate(labels):
            labels[k] = legend_map[label]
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

def get_greedy_action_from_Qs(Qs):
    greedies = [get_greedy_action_from_Q(Q) for Q in Qs]
    breakpoint()
    return greedies

def get_greedy_action_from_Q(Q):
    greedy = {}
    for state, actions in Q.items():
        max_val = max(actions.values())
        best_actions = [a for a, v in actions.items() if v == max_val]
        greedy[state] = best_actions[0] if len(best_actions) == 1 else None
    return greedy

def get_greedy_action_from_acts_dict(actions):
    if len(actions) == 0:
        return None
    max_val = max(actions.values())
    best_actions = [a for a, v in actions.items() if v == max_val]
    greedy = best_actions[0] if len(best_actions) == 1 else None
    return greedy



def relaxed_equal(a, b):
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    
    return (a == b) | (a == None) | (b == None)

from scipy.special import logsumexp


def action_log_likelihood_from_q_dict(action_dict, observed_action, beta=1.0):
    """
    action_dict: dict mapping action -> Q-value
    observed_action: actual observed action
    beta: inverse temperature. Higher beta = more greedy.
          beta = 1 / temperature.
    """
    if not action_dict:
        return np.nan

    actions = list(action_dict.keys())
    qvals = np.array([action_dict[a] for a in actions], dtype=float)

    # Find observed action in action list, allowing relaxed equality
    obs_idx = None
    for i, a in enumerate(actions):
        if relaxed_equal(a, observed_action):
            obs_idx = i
            break

    if obs_idx is None:
        return np.nan

    logits = beta * qvals
    log_probs = logits - logsumexp(logits)

    return log_probs[obs_idx]

def main(argv=None):

    args = parse_args.parse_args(argv=argv)
    args_dict = vars(args)

    list_keys_parsed, params, axis_vals, cache_chunk_spec, fig_it_list = prep_args(
        args_dict
    )

    if args_dict["memory_clear"]:
        shutil.rmtree(args_dict["cache_root"], ignore_errors=True)

    fighue = args_dict["fig_hue"]
    figstyle = args_dict["fig_style"]
    fig_prefix = args_dict["fig_prefix"]
    normalize_reward = args_dict["fig_normalize_rew"]
    errorbar = args_dict["fig_errorbar"]

    if errorbar == "":
        errorbar = None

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

    fig_it_combo_keys, fig_it_combos = dict_combinations(fig_it_dict)

    if len(fig_it_combos) == 0:
        raise ValueError("No figure iteration combinations were generated.")

    # This version follows the original behavior of using the first fig-it combo.
    combo = fig_it_combos[0]

    exec_fn_wrapped = tsmd.make_memoized_fn(
        exec_seed_point,
        axis_vals,
        cache_chunk_spec,
        args_dict["workers"],
        args_dict["cache_root"],
    )

    strat1 = args_dict["fig_const_strat1"]
    strat2 = args_dict["fig_const_strat2"]
    strats = [strat1, strat2]

    beta = args_dict.get("fig_ll_beta", 1.0)
    cols = ["strat", "tree_depth", "mem_capacity"]

    def apply_fig_combo(axis_vals_in, params_in):
        """
        Restrict axis_vals/params to the current figure-iteration combo.
        """
        axis_vals_out = copy.deepcopy(axis_vals_in)
        params_out = copy.deepcopy(params_in)

        for key_idx, key in enumerate(fig_it_combo_keys):
            if key in axis_vals_out:
                axis_vals_out[key] = [combo[key_idx]]
            elif key in params_out:
                params_out[key] = combo[key_idx]

        return axis_vals_out, params_out

    def get_trajs_for_strat(traj_strat):
        """
        Generate trajectories using traj_strat.
        These are the 'observed' trajectories/actions for one row of the 2x2 grid.
        """
        axis_vals_traj, params_traj = apply_fig_combo(axis_vals, params)
        axis_vals_traj["strat"] = [traj_strat]

        outputs_traj, out_params_traj = tsmd.run_split(
            exec_fn_wrapped,
            params_traj,
            axis_vals_traj,
        )

        # Keep the original grouping behavior, but make it a little safer.
        grouped_outputs = {}
        for output, param in zip(outputs_traj, out_params_traj):
            hue_val = param.get(fighue, None)
            style_val = param.get(figstyle, None)

            if (hue_val, style_val) not in grouped_outputs:
                grouped_outputs[(hue_val, style_val)] = []

            grouped_outputs[(hue_val, style_val)].append(output)

        group_key = (traj_strat, None)

        if group_key in grouped_outputs:
            outputs_for_strat = grouped_outputs[group_key]
        elif len(grouped_outputs) == 1:
            outputs_for_strat = next(iter(grouped_outputs.values()))
        else:
            raise KeyError(
                f"Could not find trajectory outputs for group {group_key}. "
                f"Available groups: {list(grouped_outputs.keys())}"
            )

        res_flipped = util.list_of_dicts_to_dict_of_lists(outputs_for_strat)

        obs = np.array(res_flipped["obs"])
        acts = np.array(res_flipped["acts"])
        rews = np.array(res_flipped["rews"])

        s = obs.shape
        trajs = np.empty(s[:2], dtype=object)

        for k0 in range(s[0]):
            for k1 in range(s[1]):
                traj = TrajectoryWithRew(
                    obs=obs[k0, k1].tolist(),
                    acts=acts[k0, k1].tolist(),
                    rews=rews[k0, k1].tolist(),
                    infos=None,
                    terminal=True,
                )
                trajs[k0, k1] = traj

        return {
            "obs": obs,
            "acts": acts,
            "rews": rews,
            "trajs": trajs,
            "out_params": out_params_traj,
        }

    class DataRecord2d:
        def __init__(self, data):
            self.data = data

        def get_data(self, k0, k1):
            return self.data[k0, k1]

    def evaluate_trajs_under_strat(traj_strat, eval_strat, traj_data_by_strat):
        """
        Take trajectories generated by traj_strat, feed them into the learner using
        eval_strat, and evaluate the original traj_strat actions under the learned Qs.

        This computes one cell of the 2x2 grid:

            rows    = trajectory-generating strategy
            columns = Q/evaluation strategy
        """
        traj_data = traj_data_by_strat[traj_strat]

        obs = traj_data["obs"]
        acts = traj_data["acts"]
        trajs = traj_data["trajs"]

        trajs_record = DataRecord2d(trajs)

        def traj_gen_fn(seed, k, *args, **kwargs):
            return trajs_record.get_data(seed, k)

        def exec_fn(run_params, **axis_val):
            run_params = copy.deepcopy(run_params)

            for key in axis_val:
                run_params[key] = axis_val[key]

            trajs_out, extra = tsmd.run_with_general_episodes(
                **run_params,
                traj_gen_fn=traj_gen_fn,
            )

            extra["trajs"] = trajs_out
            extra["obs"] = [traj.obs for traj in trajs_out]
            extra["acts"] = [traj.acts for traj in trajs_out]
            extra["rews"] = [traj.rews for traj in trajs_out]

            return extra, run_params

        axis_vals_eval, params_eval = apply_fig_combo(axis_vals, params)
        params_eval["output_extra"] = True
        axis_vals_eval["strat"] = [eval_strat]

        outputs_eval, run_params_eval, exec_fn_memo_eval = tsmd.run_parallel(
            exec_fn=exec_fn,
            axis_values=axis_vals_eval,
            chunk_spec=cache_chunk_spec,
            params=params_eval,
            max_workers=1,
            cache_root="cache/three_stage_markov_decision_episodes",
        )

        res_flipped_eval = util.list_of_dicts_to_dict_of_lists(outputs_eval)
        Qs_eval = np.array(res_flipped_eval["Qns"])

        action_lls = np.full(acts.shape, np.nan, dtype=float)
        greedy_acts = np.empty_like(acts, dtype=object)

        for k1 in range(obs.shape[0]):
            for k2 in range(obs.shape[1]):
                obs_ep = obs[k1, k2]

                for k, ob in enumerate(obs_ep[:-1]):
                    action_dict = Qs_eval[k1, k2].get(ob, {})
                    observed_action = acts[k1, k2, k]

                    action_lls[k1, k2, k] = action_log_likelihood_from_q_dict(
                        action_dict,
                        observed_action,
                        beta=beta,
                    )

                    greedy_acts[k1, k2, k] = get_greedy_action_from_acts_dict(
                        action_dict
                    )

        consistents = relaxed_equal(greedy_acts, acts)

        return {
            "traj_strat": traj_strat,
            "eval_strat": eval_strat,
            "action_lls": action_lls,
            "consistents": consistents,
            "run_params": run_params_eval,
        }

    def add_comparison_columns(df, traj_strat, eval_strat, level, comparison):
        df["level"] = str(level)
        df["traj_strat"] = traj_strat
        df["eval_strat"] = eval_strat
        df["comparison"] = comparison
        return df

    def save_legend(handles, labels, fname):
        fig_legend = plt.figure(figsize=(0.1, 0.04))

        for handle in handles:
            handle.set_linewidth(1.4)

        fig_legend.legend(
            title="Action stage",
            handles=handles,
            labels=labels,
            loc="center",
            frameon=True,
        )

        fig_legend.tight_layout()

        directory = "figs/three_stage_grid/"
        legend_dir = os.path.join(directory, "legends")
        os.makedirs(legend_dir, exist_ok=True)

        legend_path = os.path.join(legend_dir, fname)

        fig_legend.savefig(legend_path + ".pdf", bbox_inches="tight")
        fig_legend.savefig(legend_path + ".svg", bbox_inches="tight")

        plt.close(fig_legend)

    # -------------------------------------------------------------------------
    # 1. Generate trajectories for both strategies.
    # -------------------------------------------------------------------------
    traj_data_by_strat = {
        traj_strat: get_trajs_for_strat(traj_strat)
        for traj_strat in strats
    }

    # -------------------------------------------------------------------------
    # 2. Compute the full 2x2 grid:
    #
    #       eval strat
    #           strat1    strat2
    # traj  -----------------------
    # strat1 | self      cross
    # strat2 | cross     self
    # -------------------------------------------------------------------------
    metrics = {}

    for traj_strat in strats:
        for eval_strat in strats:
            metrics[(traj_strat, eval_strat)] = evaluate_trajs_under_strat(
                traj_strat,
                eval_strat,
                traj_data_by_strat,
            )

    # -------------------------------------------------------------------------
    # 3. Build raw and baseline-subtracted dataframes.
    #
    # For each trajectory strategy, the baseline is its diagonal cell:
    #
    #     baseline for strat1 trajectories = metrics[(strat1, strat1)]
    #     baseline for strat2 trajectories = metrics[(strat2, strat2)]
    #
    # Baseline-subtracted quantities are only computed for cross-evaluations.
    # -------------------------------------------------------------------------
    dfs_raw = []
    dfs_bs = []

    for traj_strat in strats:
        baseline = metrics[(traj_strat, traj_strat)]

        action_lls_base = baseline["action_lls"]
        consistents_base = baseline["consistents"]

        for eval_strat in strats:
            result = metrics[(traj_strat, eval_strat)]

            action_lls_eval = result["action_lls"]
            consistents_eval = result["consistents"]
            run_params_eval = result["run_params"]

            is_cross_eval = traj_strat != eval_strat
            comparison = "cross" if is_cross_eval else "self"

            # Usually there are two action stages here, but use the actual
            # third dimension to avoid hard-coding [0, 1].
            n_levels = action_lls_eval.shape[2]

            for level in range(n_levels):
                df = expand_parameters(
                    (
                        action_lls_eval[:, :, level],
                        consistents_eval[:, :, level],
                    ),
                    run_params_eval,
                    cols,
                    ("ll", "cons"),
                )

                df["p_obs"] = np.exp(df["ll"])

                if args_dict["fig_avg_over_seeds"]:
                    df = avg_df_over_vars(
                        df,
                        avg_var="seed",
                        y_vars=("ll", "p_obs", "cons"),
                    )

                df = add_comparison_columns(
                    df,
                    traj_strat=traj_strat,
                    eval_strat=eval_strat,
                    level=level,
                    comparison=comparison,
                )

                dfs_raw.append(df.copy())

                if is_cross_eval:
                    ll_bs = (
                        action_lls_eval[:, :, level]
                        - action_lls_base[:, :, level]
                    )

                    p_obs_bs = (
                        np.exp(action_lls_eval[:, :, level])
                        - np.exp(action_lls_base[:, :, level])
                    )

                    cons_bs = (
                        consistents_eval[:, :, level].astype(float)
                        - consistents_base[:, :, level].astype(float)
                    )

                    df_bs = expand_parameters(
                        (
                            ll_bs,
                            p_obs_bs,
                            cons_bs,
                        ),
                        run_params_eval,
                        cols,
                        (
                            "ll_bs",
                            "p_obs_bs",
                            "cons_bs",
                        ),
                    )

                    if args_dict["fig_avg_over_seeds"]:
                        df_bs = avg_df_over_vars(
                            df_bs,
                            avg_var="seed",
                            y_vars=("ll_bs", "p_obs_bs", "cons_bs"),
                        )

                    df_bs = add_comparison_columns(
                        df_bs,
                        traj_strat=traj_strat,
                        eval_strat=eval_strat,
                        level=level,
                        comparison="cross",
                    )

                    df_bs["baseline_eval_strat"] = traj_strat

                    dfs_bs.append(df_bs.copy())

    df_combined = pd.concat(dfs_raw, ignore_index=True)

    if len(dfs_bs) > 0:
        df_combined_bs = pd.concat(dfs_bs, ignore_index=True)
    else:
        df_combined_bs = None

    os.makedirs("figs/three_stage_grid/pdf", exist_ok=True)
    os.makedirs("figs/three_stage_grid/svg", exist_ok=True)

    # -------------------------------------------------------------------------
    # 4. Plot raw 2x2 grid.
    # -------------------------------------------------------------------------
    cols = df_combined.columns
    traj_strat_vals = df_combined["traj_strat"].unique()
    eval_strat_vals = df_combined["eval_strat"].unique()
    for y in ("p_obs", "ll", "cons"):
        for ts in traj_strat_vals:
            for cs in eval_strat_vals:
                if y == 'cons':
                    fname_single = f"{fig_prefix}{ts}_{cs}"
                else:
                    fname_single = f"{fig_prefix}{y}_{ts}_{cs}"
                dfp = df_combined[(df_combined["traj_strat"]==ts)&(df_combined["eval_strat"]==cs)]
                fig, ax = plt.subplots(figsize=(2.2, 1.8))
                g = sns.lineplot(
                    ax=ax,
                    data=dfp,
                    x="episode",
                    y=y,
                    hue="level",
                    errorbar=errorbar,
                    legend=False,
                )
                # ax.axhline(0.0, color="k", linewidth=0.6, linestyle="--")
                # handles, labels = ax.get_legend_handles_labels()
                # ax.legend_.remove()
                ax.set_ylabel(y)
                fig.tight_layout()
                fig.savefig(
                    f"figs/three_stage_grid/pdf/consist_{fname_single}.pdf",
                    bbox_inches="tight",
                )
                fig.savefig(
                    f"figs/three_stage_grid/svg/consist_{fname_single}.svg",
                    bbox_inches="tight",
                )
        g = sns.relplot(
            data=df_combined,
            x="episode",
            y=y,
            hue="level",
            row="traj_strat",
            col="eval_strat",
            kind="line",
            errorbar=errorbar,
            height=1.2,
            aspect=1.5,
        )

        g.set_axis_labels("episode", y)
        g.set_titles("")
        g._legend.remove()
        # g.set_titles(
        #     row_template="trajs: {row_name}",
        #     col_template="eval: {col_name}",
        # )

        fname = f"{fig_prefix}{y}_2x2_{strat1}_{strat2}"

        g.figure.savefig(
            f"figs/three_stage_grid/pdf/consist_{fname}.pdf",
            bbox_inches="tight",
        )
        g.figure.savefig(
            f"figs/three_stage_grid/svg/consist_{fname}.svg",
            bbox_inches="tight",
        )

        plt.close(g.figure)

    # -------------------------------------------------------------------------
    # 5. Plot baseline-subtracted cross-evaluation quantities only.
    # -------------------------------------------------------------------------
    if df_combined_bs is not None:
        cols = df_combined_bs.columns
        traj_strat_vals = df_combined_bs["traj_strat"].unique()
        eval_strat_vals = df_combined_bs["eval_strat"].unique()
        for y in ("p_obs_bs", "ll_bs", "cons_bs"):
            for ts in traj_strat_vals:
                for cs in eval_strat_vals:
                    fname_single = f"{fig_prefix}{y}_{ts}_{cs}"
                    dfp = df_combined_bs[(df_combined_bs["traj_strat"]==ts)&(df_combined_bs["eval_strat"]==cs)]
                    fig, ax = plt.subplots(figsize=(2.2, 1.8))
                    # fig, ax = plt.subplots()
                    g = sns.lineplot(
                        ax=ax,
                        data=dfp,
                        x="episode",
                        y=y,
                        hue="level",
                        errorbar=errorbar,
                        legend=False,
                    )
                    ax.axhline(0.0, color="k", linewidth=0.6, linestyle="--")
                    # handles, labels = ax.get_legend_handles_labels()
                    # ax.legend_.remove()
                    ax.set_ylabel(y)
                    fig.tight_layout()
                    fig.savefig(
                        f"figs/three_stage_grid/pdf/consist_{fname_single}.pdf",
                        bbox_inches="tight",
                    )
                    fig.savefig(
                        f"figs/three_stage_grid/svg/consist_{fname_single}.svg",
                        bbox_inches="tight",
                    )
            # g = sns.relplot(
            #     data=df_combined_bs,
            #     x="episode",
            #     y=y,
            #     hue="level",
            #     row="traj_strat",
            #     col="eval_strat",
            #     kind="line",
            #     errorbar=errorbar,
            #     height=1.2,
            #     aspect=1.5,
            # )
            #
            # for ax in g.axes.flat:
            #     ax.axhline(0.0, color="k", linewidth=0.6, linestyle="--")
            #
            # g.set_axis_labels("episode", y)
            # g._legend.remove()
            # g.set_titles("")
            # # g.set_titles(
            # #     row_template="trajs: {row_name}",
            # #     col_template="eval: {col_name}",
            # # )
            #
            # fname = f"{fig_prefix}{y}_cross_baseline_subtracted_{strat1}_{strat2}"
            #
            # g.figure.savefig(
            #     f"figs/three_stage_grid/pdf/consist_{fname}.pdf",
            #     bbox_inches="tight",
            # )
            # g.figure.savefig(
            #     f"figs/three_stage_grid/svg/consist_{fname}.svg",
            #     bbox_inches="tight",
            # )
            #
            # plt.close(g.figure)
            #

if __name__ == "__main__":
    main()
