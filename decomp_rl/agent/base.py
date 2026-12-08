
# class FunctionalModel:
#     """
#     A lightweight wrapper around a Haiku-transformed model and its parameters.
#
#     This class enables convenient function-like usage of a JAX/Haiku model:
#         model(s, a)  # instead of apply_fn(params, None, s, a)
#
#     Designed for use with Haiku `hk.transform(...)` or `hk.transform_with_state(...)`.
#
#     Attributes:
#         apply_fn (Callable): The apply function returned by `hk.transform(...)`.
#             Signature: `(params, rng, *args) -> output`
#         params (PyTree): The model parameters (e.g., from `init(...)`).
#         rng (Optional): A PRNGKey, or None if the model is deterministic.
#
#     Example:
#         >>> def q_fn(s, a):
#         ...     return LinearQApproximator()(s, a)
#
#         >>> q_transformed = hk.transform(q_fn)
#         >>> params = q_transformed.init(rng, dummy_s, dummy_a)
#         >>> Q = FunctionalModel(q_transformed.apply, params)
#
#         >>> Q(s, a)  # Calls apply_fn(params, None, s, a)
#     """
#
#     def __init__(
#         self,
#         apply_fn: Callable[..., Any],
#         params: Any,
#         rng: Optional[jax.Array] = None,
#     ):
#         self.apply_fn = apply_fn
#         # self.apply_fn = jax.jit(apply_fn)
#         self.params = params
#         self.rng = rng  # usually None for deterministic models
#
#     def __call__(self, *args, **kwargs) -> Any:
#         """Evaluate the model with the current parameters and (optional) RNG."""
#         return self.apply_fn(self.params, self.rng, *args, **kwargs)
#
#     # def update_params(self, new_params: Any) -> "FunctionalModel":
#     #     """Returns a new FunctionalModel with updated parameters."""
#     #     return FunctionalModel(self.apply_fn, new_params, self.rng)
#     def set_params(self, new_params):
#         """Replace parameters in-place."""
#         self.params = new_params
#
#     def with_rng(self, rng: jax.Array) -> "FunctionalModel":
#         """Returns a new FunctionalModel with an updated RNG."""
#         return FunctionalModel(self.apply_fn, self.params, rng)
