import copy

from decomp_rl.util import util

# import jax

# from decomp_rl.agent.q_functions import QFunction

# def offline_sarsa_lambd_tree(Q, episode, alpha=0.1, gamma=0.99, lambd=0.0):
#     """
#     Q: dict-like Q[s][a] -> float
#     episode: iterable of (s, a, r, s_next, a_next); use a_next=None at terminal
#         Assume ordered from root to leaf.
#     """
#     episode = list(episode)[::-1]
#
#     Qnew = copy.deepcopy(Q)
#     # if isinstance(episode, SARSATransitions):
#     #     episode =
#
#     # eligibility traces for state-action pairs
#     e = defaultdict(float)
#
#     # keep a list so we can efficiently decay/update all visited pairs
#     visited_sa = []
#
#     for s, a, r, s_next, a_next, done in episode:
#         # one-step SARSA TD error
#         q_sa = Qnew[s][a]
#         q_next = 0.0 if a_next is None else Qnew[s_next][a_next]
#         delta = r + gamma * q_next - q_sa
#
#         # decay existing traces
#         for sa in visited_sa:
#             e[sa] *= gamma * lambd
#
#         # increment trace for the current (s,a)
#         sa_now = (s, a)
#         if sa_now not in e:
#             visited_sa.append(sa_now)
#         e[sa_now] += 1.0
#
#         # update all visited state-action pairs
#         for ss, aa in visited_sa:
#             Qnew[ss][aa] += alpha * delta * e[(ss, aa)]
#         breakpoint()
#
#     return Qnew
#

def offline_sarsa_lambd(
    Q,
    episode,
    alpha=0.1,
    gamma=0.99,
    lambd=0.0,
    *,
    adaptive=False,
    sa_counts=None,
    count_offset=1.0,
    policy=None,
):
    """
    Q: dict-like Q[s][a] -> float
    episode: iterable of (s, a, r, s_next, a_next, done)

    When adaptive=True, uses per-(s,a) visit counts to set:
        alpha_n = 1 / (n + count_offset)
        lambda_n = n / (n + count_offset)
    where n is the visit count for the current (s,a).

    If policy is provided, uses Expected SARSA with
        V(s_next) = sum_a' policy[s_next][a'] * Q[s_next][a']
    and applies a continuation factor p(s,a) = n/(n+count_offset)
    when adaptive=True.
    """
    # Qnew = defaultdict()
    Qnew = util.DefaultDictClean(lambda: util.DefaultDictClean(float))
    for s in Q.keys():
        Qnew[s].update(copy.deepcopy(Q[s]))
    # Qnew.update(copy.deepcopy(Q))
    V = util.DefaultDictClean(float)
    # if isinstance(episode, SARSATransitions):
    #     episode =

    # eligibility traces for state-action pairs
    e = util.DefaultDictClean(float)

    # keep a list so we can efficiently decay/update all visited pairs
    visited_sa = []

    if adaptive:
        if sa_counts is None:
            raise ValueError("sa_counts must be provided when adaptive=True")
        if count_offset <= 0:
            raise ValueError("count_offset must be > 0 when adaptive=True")
    counts = sa_counts or {}

    for s, a, r, s_next, a_next, done in episode:
        if adaptive:
            sa_now = (s, a)
            n_visits = counts.get(sa_now, 0) + 1
            counts[sa_now] = n_visits
            alpha_step = 1.0 / (n_visits + count_offset)
            lambda_step = n_visits / (n_visits + count_offset)
            cont_prob = n_visits / (n_visits + count_offset)
        else:
            sa_now = (s, a)
            alpha_step = alpha
            lambda_step = lambd
            cont_prob = 1.0
        # one-step SARSA TD error
        q_sa = Qnew[s][a]
        # try:
        #     q_sa = Qnew[s][a]
        # except KeyError:
        #     breakpoint()
        # q_sa = Qnew.get(s, {}).get(a, 0.0)  # default to 0 if missing
        if policy is not None:
            assert policy is not None
            pi_snext = policy.get(s_next, {})
            v_next = 0.0
            for act, pi in pi_snext.items():
                v_next += pi * Qnew[s_next][act]
        else:
            v_next = 0.0 if a_next is None else Qnew[s_next][a_next]
        delta = r + gamma * cont_prob * v_next - q_sa

        # decay existing traces
        for sa in visited_sa:
            e[sa] *= gamma * lambda_step

        # increment trace for the current (s,a)
        if sa_now not in e:
            visited_sa.append(sa_now)
        e[sa_now] += 1.0

        # update all visited state-action pairs
        for ss, aa in visited_sa:
            Qnew[ss][aa] += alpha * delta * e[(ss, aa)]
        V[s_next] = v_next

    return Qnew, V


def offline_sarsa(Q, episode, alpha=0.1, gamma=0.99):
    """
    Performs offline SARSA value estimation over a single episode.
    If episode comes from a policy rollout,
    then this can be seen as a ``batch'' SARSA update of the Q function (compared
    to updating Q and immediately using that updated value to update the policy
    in an online fashion, and not to be confused with batching over multiple
    trajectories).

    Parameters:
        Q (dict of dict): Q[state][action] is the Q value. Read only.
        episode (iterable): Each episode is an iterable of (s, a, r, s', a') tuples.  Read only.
        alpha (float): Learning rate.
        gamma (float): Discount factor.

    This is Sarsa(0).

    Returns:
        Q (dict): The Q-value function as a nested dictionary Q[s][a].
    """
    Q = Q.copy()

    # for episode in episodes:
    for s, a, r, s_next, a_next in episode:
        # Q(s, a) ← Q(s, a) + α * [r + γ * Q(s', a') - Q(s, a)]
        td_target = r + gamma * Q[s_next][a_next]
        td_error = td_target - Q[s][a]
        Q[s][a] += alpha * td_error

    return Q


# def offline_sarsa_gradient_descent(Qfun: QFunction, episode, alpha=0.1, gamma=0.99):
#     """
#     Performs offline SARSA value estimation over a single episode.
#     If episode comes from a policy rollout,
#     then this can be seen as a ``batch'' SARSA update of the Q function (compared
#     to updating Q and immediately using that updated value to update the policy
#     in an online fashion, and not to be confused with batching over multiple
#     trajectories).
#
#     This is Sarsa(0).
#
#     Parameters:
#         Q (Qfunction): apply_fn + params bundled
#         episode (iterable): Each episode is an iterable of (s, a, r, s', a') tuples.  Read only.
#         alpha (float): Learning rate.
#         gamma (float): Discount factor.
#
#     Returns:
#         # Q (dict): The Q-value function as a nested dictionary Q[s][a].
#     """
#     params = Qfun.params
#     # for episode in episodes:
#     for s, a, r, s_next, a_next in episode:
#
#         def loss_fn(p):
#             q_sa = Qfun.apply_fn(p, None, s, a).squeeze()
#             q_snext_anext = Qfun.apply_fn(p, None, s_next, a_next).squeeze()
#             target = r + gamma * q_snext_anext
#             return 0.5 * (q_sa - target) ** 2
#
#         grads = jax.grad(loss_fn)(params)
#         # Do parameter update by applying a gradient descent step to
#         # every parameter in the tree.
#         params = jax.tree.map(lambda p, g: p - alpha * g, params, grads)
#         breakpoint()
#
#         # TODO: Q(s, a) ← Q(s, a) + α * [r + γ * Q(s', a') - Q(s, a)]
#
#     return QFunction(Qfun.apply_fn, params)
