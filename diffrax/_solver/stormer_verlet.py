from collections.abc import Callable
from typing import ClassVar, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.lax as lax
import jax.numpy as jnp
from equinox.internal import ω
from jaxtyping import ArrayLike, Float, PyTree

from .._custom_types import Args, BoolScalarLike, DenseInfo, RealScalarLike, VF
from .._heuristics import is_sde
from .._local_interpolation import LocalLinearInterpolation
from .._solution import RESULTS
from .._term import AbstractTerm
from .base import AbstractAdaptiveSolver


Ya: TypeAlias = PyTree[Float[ArrayLike, "?*y"], " Y"]  # pyright: ignore[reportUndefinedVariable]
Yb: TypeAlias = PyTree[Float[ArrayLike, "?*y"], " Y"]  # pyright: ignore[reportUndefinedVariable]

_ErrorEstimate: TypeAlias = tuple[Ya, Yb] | None
# `g(t0, v0)`; with `error_estimate=True`, also `g` at the start of the previous
# accepted step and that step's control (zero if there is none).
_SolverState: TypeAlias = VF | tuple[VF, VF, RealScalarLike]


class StormerVerlet(AbstractAdaptiveSolver):
    r"""Störmer--Verlet method, in its velocity Verlet (kick-drift-kick leapfrog) form.

    2nd order symplectic method. Supports adaptive step sizing if
    `error_estimate=True`. Uses 1st order local linear interpolation for dense/ts
    output.

    Letting `v, w = y0` and `f, g = terms`, each step is a half step of `w`, a full
    step of `v`, and another half step of `w`:

    $w_{1/2} = w_0 + \frac{h}{2} g(t_0, v_0)$

    $v_1 = v_0 + h f(t_{1/2}, w_{1/2})$

    $w_1 = w_{1/2} + \frac{h}{2} g(t_1, v_1)$

    with $t_{1/2} = (t_0 + t_1)/2$.

    The vector field `g(t_1, v_1)` from the end of one step is reused at the start of
    the next, so each step costs one evaluation of each of `f` and `g`. After a jump
    (e.g. from `jump_ts`) it is evaluated afresh.

    With `error_estimate=True`, each step also estimates its local error, at the cost
    of one JVP of `f` and no extra evaluation of `g`. With $a(t) = g(t, v(t))$ along
    the solution, the local errors are, to leading order,

    $v_1 - v(t_1) = -\frac{h^3}{6} f'(w) \frac{\mathrm{d}a}{\mathrm{d}t}$

    $w_1 - w(t_1) = \frac{h^3}{12} \frac{\mathrm{d}^2a}{\mathrm{d}t^2}$

    with $f'$ the derivative of $f$ with respect to $w$. (When $f$ is nonlinear in $w$
    or depends on $t$, the error in $v$ has further terms, in second derivatives of
    $f$, which the estimate leaves out.) The estimate takes
    $\frac{\mathrm{d}a}{\mathrm{d}t}$ from the vector fields at the start and end of
    the step, and $\frac{\mathrm{d}^2a}{\mathrm{d}t^2}$ from a second difference with
    the vector field at the start of the previous accepted step. On the first step,
    after a jump, and after a step in the other direction, there is no previous step,
    and the error in `w` is instead estimated as $\frac{h}{2} (a_1 - a_0)$, the
    difference from an explicit Euler step. This is larger than the true error for
    small $h$, so the step size controller takes a smaller step than it needs to after
    a restart.

    !!! warning

        The step size chosen by an adaptive step size controller depends on the
        state, so a solve with adaptive steps is neither symplectic nor reversible:
        for example the energy error of a Hamiltonian system grows over time instead
        of staying bounded. Use a constant step size when that matters.

    ??? cite "Reference"

        ```bibtex
        @article{hairer2003geometric,
            title={Geometric numerical integration illustrated by the
                   St{\"o}rmer--Verlet method},
            author={Hairer, Ernst and Lubich, Christian and Wanner, Gerhard},
            journal={Acta Numerica},
            volume={12},
            pages={399--450},
            year={2003},
            publisher={Cambridge University Press}
        }
        ```
    """

    term_structure: ClassVar = (AbstractTerm, AbstractTerm)
    interpolation_cls: ClassVar[Callable[..., LocalLinearInterpolation]] = (
        LocalLinearInterpolation
    )

    error_estimate: bool = eqx.field(default=False, static=True)

    def order(self, terms):
        return 2

    def error_order(self, terms):
        if is_sde(terms):
            return None
        else:
            return 3

    def init(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
    ) -> _SolverState:
        _, term_2 = terms
        y0_1, _ = y0
        vf0_2 = term_2.vf(t0, y0_1, args)
        if self.error_estimate:
            return vf0_2, vf0_2, jnp.zeros_like(term_2.contr(t0, t1))
        else:
            return vf0_2

    def step(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
        solver_state: _SolverState,
        made_jump: BoolScalarLike,
    ) -> tuple[tuple[Ya, Yb], _ErrorEstimate, DenseInfo, _SolverState, RESULTS]:
        term_1, term_2 = terms
        y0_1, y0_2 = y0

        # `g(t0, v0)`, stored from the end of the previous step. After a jump it has to
        # be recomputed; `made_jump` is a static `False` when no jump is possible.
        vf0_2 = solver_state[0] if self.error_estimate else solver_state
        if made_jump is not False:
            vf0_2 = lax.cond(
                eqxi.unvmap_any(made_jump),
                lambda: term_2.vf(t0, y0_1, args),
                lambda: vf0_2,
            )

        thalf = 0.5 * (t0 + t1)
        control1 = term_1.contr(t0, t1)
        control2 = term_2.contr(t0, t1)
        half_control2 = (0.5 * control2**ω).ω

        yhalf_2 = (y0_2**ω + term_2.prod(vf0_2, half_control2) ** ω).ω
        y1_1 = (y0_1**ω + term_1.vf_prod(thalf, yhalf_2, args, control1) ** ω).ω
        vf1_2 = term_2.vf(t1, y1_1, args)
        y1_2 = (yhalf_2**ω + term_2.prod(vf1_2, half_control2) ** ω).ω

        y1 = (y1_1, y1_2)
        dense_info = dict(y0=y0, y1=y1)
        if not self.error_estimate:
            return y1, None, dense_info, vf1_2, RESULTS.successful

        # The leading-order local errors from the docstring. `h` is the control rather
        # than `t1 - t0`, as only the control has the right sign when solving backwards
        # in time.
        h = control2
        _, vfprev_2, k = solver_state
        # After a jump the previous step's vector field no longer applies.
        k = jnp.where(made_jump, 0, k)
        dvf_2 = (vf1_2**ω - vf0_2**ω).ω
        _, df = jax.jvp(
            lambda w: term_1.vf(thalf, w, args),
            (yhalf_2,),
            (term_2.prod(dvf_2, -h / 6),),
        )
        y_error_1 = term_1.prod(df, control1)
        # Whether there is a previous step in the same direction. Where there is not,
        # the denominators are replaced so that gradients stay finite.
        has_prev = h * k > 0
        coeff = h**2 / jnp.where(has_prev, 6 * (h + k), 1)
        coeff_dvf = jnp.where(has_prev, coeff, 0.5 * h)
        coeff_prev = jnp.where(has_prev, coeff * h / jnp.where(has_prev, k, 1), 0)
        y_error_2 = (
            term_2.prod(dvf_2, coeff_dvf) ** ω
            - term_2.prod((vf0_2**ω - vfprev_2**ω).ω, coeff_prev) ** ω
        ).ω
        y_error = (y_error_1, y_error_2)
        solver_state = (vf1_2, vf0_2, h)
        return y1, y_error, dense_info, solver_state, RESULTS.successful

    def func(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
    ) -> VF:
        term_1, term_2 = terms
        y0_1, y0_2 = y0
        f1 = term_1.vf(t0, y0_2, args)
        f2 = term_2.vf(t0, y0_1, args)
        return f1, f2


StormerVerlet.__init__.__doc__ = """**Arguments:**

- `error_estimate`: whether to estimate the local error of each step, so that the
    solver can be used with an adaptive step size controller such as
    [`diffrax.PIDController`][]. Defaults to `False`, as it adds to the solver state
    and is not needed with a constant step size. The estimate differentiates the
    vector field of the first term in forward mode, so it must support `jax.jvp`, and
    the control of the second term must be a single array (so not, for example, that
    of a [`diffrax.MultiTerm`][]).
"""
