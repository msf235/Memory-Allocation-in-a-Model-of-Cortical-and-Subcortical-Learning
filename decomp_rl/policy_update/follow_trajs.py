import copy


def update_policy_from_trajs(policy, trajs, env, epsilon=0.0):
    policy = copy.deepcopy(policy)
    traj_acts = {}
    for traj in trajs:
        n_states = len(traj.obs)
        tot_rew = sum(traj.rews)
        for k in range(n_states - 1):
            state = traj.obs[k]
            valid_actions = env._get_valid_actions(state)
            act = traj.acts[k]
            if state not in traj_acts:
                traj_acts[state] = set()
            traj_acts[state].add(act)
            policy[state] = {}
            for vact in valid_actions:
                if vact == act:
                    policy[state][vact] = tot_rew - epsilon
                elif vact not in traj_acts[state]:
                    policy[state][vact] = epsilon

    # Now normalize policy
    for state, act_dict in policy.items():
        act_dict_sum = sum(act_dict.values())
        for act in act_dict:
            act_dict[act] = act_dict[act] / act_dict_sum

    return policy
