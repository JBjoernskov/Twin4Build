# Local application imports
import twin4build.core as core
from twin4build.systems.saref4syst.declarations import Input, Output, Parameter


class WeightedSumSystem(core.System):
    r"""
    Weighted Sum System.

    Reduces a vector input to one scalar output, the weighted sum of its
    elements:

    .. math::

        y = \sum_i w_i \, x_i

    With every weight 1 (the default) each element counts once (a plain sum).
    Useful for totals over many components (the heating power of every
    radiator in a building) and for weighted means (an area-weighted
    overheating over every zone, with the weights the zones' floor areas over
    the total).  Differentiable, so a weighted sum can be an objective of the
    Optimizer.

    The weights are a parameter, one value per slot of ``inputs``: ``forward``
    reads them from ``p``, a tensor on the model's device like every other
    parameter, so a step makes no tensor from host data (which a step captured
    as a CUDA graph cannot do).  They have no bounds, so they are not
    estimated unless a caller gives bounds.

    Inputs:
        - "inputs": Vector of values to sum, one slot per connection.

    Outputs:
        - "value": The weighted sum of the input values.

    Args:
        weights: One weight per slot of ``inputs``, in slot order, or one
            number for every slot.  1 (the default) sums the elements
            unweighted; ``None`` (a model saved before the weights were a
            parameter) likewise.
        **kwargs: Additional keyword arguments
    """

    inputs = Input(size="wired", doc="Values to sum, one slot per connection")
    value = Output(doc="The weighted sum of the input values")
    weights = Parameter(1.0, per_slot=inputs, doc="The weight of each slot of inputs [-]")

    def forward(self, x, inputs, p, step_size):
        """Stateless: the weighted sum over the slots of ``inputs``.

        ``values`` is ``(..., n_v)``: ``(n_s, n_c, n_v)`` or ``(rows, n_v)``
        with the copies fastest along the rows.  ``p["weights"]`` holds one
        weight per slot of every copy, flat (``n_c * n_v`` values), or one for
        every slot."""
        values = inputs["inputs"]
        weights = (p or {}).get("weights")
        if weights is None:
            return x, {"value": values.sum(dim=-1)}
        n_v = values.shape[-1]
        if weights.numel() == 1:
            return x, {"value": (values * weights.reshape(())).sum(dim=-1)}
        if weights.numel() % n_v:
            raise ValueError(f"{self.id}: {weights.numel()} weights for {n_v} input slots")
        w = weights.reshape(-1, n_v).to(dtype=values.dtype)
        if w.shape[0] > 1 and values.dim() == 2 and values.shape[0] != w.shape[0]:
            # rows of every simulation, the copies fastest: the copies' weights repeat over the simulations
            if values.shape[0] % w.shape[0]:
                raise ValueError(f"{self.id}: {w.shape[0]} copies' weights for {values.shape[0]} rows")
            w = w.repeat(values.shape[0] // w.shape[0], 1)
        elif w.shape[0] == 1:
            w = w.reshape(n_v)
        return x, {"value": (values * w).sum(dim=-1)}
