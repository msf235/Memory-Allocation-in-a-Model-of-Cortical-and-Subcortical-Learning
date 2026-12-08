import copy
from collections import defaultdict

# from decomp_rl.agent.base import FunctionalModel
from decomp_rl.util import spaces as spaces_util

Position = spaces_util.Position

# from jax import config

# config.update("jax_disable_jit", True)


def offline_td(V, episode, alpha=0.1, gamma=0.99, lambd=0.0):
    Vnew = copy.deepcopy(V)

    losses = []
    e = defaultdict(float)
    visited_s = []
    for s, s_next, r in episode:
        delta = r + gamma * V[s_next] - V[s]
        visited_s.append(s)
        for s2 in visited_s:
            e[s2] *= gamma * lambd
        e[s] += 1
        Vnew[s] = V[s] + alpha * delta * e[s]

    return Vnew


# def offline_td_gradient_descent(Vfun, episode, alpha=0.1, gamma=0.99):
#     params = Vfun.params
#     losses = []
#     for s, a, s_next, r in episode:
#
#         def loss_fn(p):
#             v_s = Vfun.apply_fn(p, None, s).squeeze()
#             v_snext = Vfun.apply_fn(p, None, s_next).squeeze()
#             v_target = r + gamma * v_snext
#             val = 0.5 * (v_s - v_target) ** 2
#             return val
#
#         loss = loss_fn(params)
#         losses.append(loss.item())
#         # grads = jax.grad(loss_fn)(params)
#         v_s = Vfun.apply_fn(params, None, s).squeeze()
#         v_snext = Vfun.apply_fn(params, None, s_next).squeeze()
#         target = r + gamma * v_snext
#         grads = (v_s - target) @ s
#         # TODO: change to gradient ascent
#         params = jax.tree.map(lambda p, g: p - alpha * g, params, grads)
#     print()
#     print(sum(losses) / len(losses))
#     print()
#     return FunctionalModel(Vfun.apply_fn, params)


# def offline_td_gradient_descent_linear(
#     Vfun,
#     episode,
#     alpha=0.1,
#     gamma=0.99,
#     lambd=0.0,
# ):
#     params = Vfun.params
#     key = list(params.keys())[0]
#     e = jnp.zeros_like(params[key]["w"])
#     for s, s_next, r in episode:
#
#         v_s = Vfun(s).squeeze()
#         v_snext = Vfun(s_next).squeeze()
#
#         delta = v_s - (gamma * v_snext + r)
#         grad_v = s.reshape(-1, 1)
#         e = gamma * lambd * e + grad_v
#         grads = delta * e
#         grad_dict = {
#             key: {
#                 "w": grads.reshape(-1, 1),
#                 "b": jnp.array([0]),
#             }
#         }
#         params = jax.tree.map(lambda p, g: p - alpha * g, params, grad_dict)
#     return FunctionalModel(Vfun.apply_fn, params)


def make_td_update_fn(apply_fn, gamma=0.99, lambd=0.0, alpha=0.1):
    def td_step(carry, transition):
        params, eligibility = carry
        s = transition["s"]
        s_next = transition["s_next"]
        r = transition["r"]

        # Forward pass
        v_s = apply_fn(params, None, s).squeeze()
        v_snext = apply_fn(params, None, s_next).squeeze()

        # TD error and eligibility trace
        delta = v_s - (gamma * v_snext + r)
        grad_v = s.reshape(-1, 1)
        eligibility = gamma * lambd * eligibility + grad_v
        grad = delta * eligibility

        key = list(params.keys())[0]

        # Construct a gradient dict for tree map
        grad_dict = {
            key: {
                "w": grad,
                "b": jnp.array([0.0]),
            }
        }

        # Gradient descent step
        new_params = jax.tree_util.tree_map(
            lambda p, g: p - alpha * g, params, grad_dict
        )
        return (new_params, eligibility), None  # No need to collect outputs

    # @jax.jit
    def update_fn(params, episode):
        key = list(params.keys())[0]
        eligibility_0 = jnp.zeros_like(params[key]["w"])
        (final_params, _), _ = jax.lax.scan(td_step, (params, eligibility_0), episode)
        return final_params

    return update_fn


def offline_td_gradient_descent_linear_jax(params, episode, update_fn):
    return update_fn(params, episode)


def offline_td_gradient_descent_linear_avg(
    Vfun,
    episode,
    alpha=0.1,
    gamma=0.99,
    lambd=0.0,
):
    params = Vfun.params
    key = list(params.keys())[0]
    e = jnp.zeros_like(params[key]["w"])
    grads = []
    for s, s_next, r in episode:

        v_s = Vfun(s).squeeze()
        v_snext = Vfun(s_next).squeeze()

        delta = v_s - (gamma * v_snext + r)
        grad_v = s.reshape(-1, 1)
        e = gamma * lambd * e + grad_v
        grads.append(delta * e)
    grads_avg = jnp.mean(jnp.array(grads), axis=0)
    grad_dict = {
        key: {
            "w": grads_avg.reshape(-1, 1),
            # "b": (v_s - v_target).reshape(1),
            "b": jnp.array([0.0]),
        }
    }
    params = jax.tree.map(lambda p, g: p - alpha * g, params, grad_dict)
    Vfun.set_params(params)
