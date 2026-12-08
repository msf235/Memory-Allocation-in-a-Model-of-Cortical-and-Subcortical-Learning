# import haiku as hk
# import jax.numpy as jnp
#
#
# class LinearVApproximator(hk.Module):
#     """A hk.Module that defines how V-values are computed. It's the underlying
#     architecture."""
#
#     def __init__(self, *args, name=None, **kwargs):
#         super().__init__(name=name)
#         self.linear = hk.Linear(1)
#
#     def __call__(self, state):
#         return self.linear(state)
#
#
# # class VFunction:  # TODO: generalize
# #     """A callable object that holds parameters and apply function. Architecture-agnostic."""
# #
# #     def __init__(self, apply_fn, params):
# #         self.apply_fn = apply_fn
# #         self.params = params
# #
# #     def __call__(self, s, a):
# #         return self.apply_fn(self.params, None, s, a)
