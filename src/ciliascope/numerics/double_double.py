"""Double-double arithmetic: a value carried as an unevaluated sum ``hi + lo``.

A double-double holds about 106 bits of significand in two float64 words,
``hi`` (the float64 nearest the value) and ``lo`` (the rounding error of
``hi``). It is used where a float64 accumulation would lose bits to
cancellation, for example the centred second-moment sums behind a mask's
ellipse axes.

Every function is compiled with numba and takes and returns plain float64
words; a double-double is passed as two arguments and returned as a
``(hi, lo)`` tuple.

Notes
-----
The finite arithmetic follows the operation order of ``twofloat`` 0.8.4,
which attributes its building blocks to [1]_: Fast2Sum, 2Sum, 2Prod with a
fused multiply-add, and the double-word sum (Algorithm 6) and product
(Algorithm 12), each evaluated in the operation order written in its
function. The square root is the one-step Newton refinement of the float64
reciprocal square root of [2]_. The quotient is a reciprocal-then-multiply
form that retains only roughly float64 accuracy; see :func:`dd_div`.

A zero high word in a divisor raises ``ZeroDivisionError``. Equality
rejects a NaN in any word of either operand, where that library's check
is asymmetric. No claim is made about the results on invalid values.

Accuracy was measured against exact rational and high-precision
square-root references on sampled normal-range operands; those thresholds
are sampled requirements, not bounds for every finite operand, and
intermediate overflow and underflow are outside them.

The fused multiply-add must round ``x * y + z`` once. It is the LLVM
``llvm.fma.f64`` intrinsic, because Python 3.12 has no ``math.fma`` and
NumPy has no fused multiply-add, and a separately rounded ``x * y + z``
loses the error term of the product that 2Prod exists to recover. When
numba compilation is disabled (``NUMBA_DISABLE_JIT``), the fused
multiply-add is computed exactly in rational arithmetic and rounded once,
which gives the same float64.

References
----------
.. [1] Joldes, Muller and Popescu, "Tight and rigorous error bounds for
   basic building blocks of double-word arithmetic", ACM Trans. Math.
   Softw. 44(2), 2017.
.. [2] Karp and Markstein (1997).
"""

from __future__ import annotations

import math
from fractions import Fraction

from llvmlite import ir
from numba import config as numba_config
from numba.core import cgutils, types
from numba.extending import intrinsic

from ciliascope.numerics._kernel_cache import cached_njit

__all__ = [
    "fma",
    "dd_fast_two_sum",
    "dd_two_sum",
    "dd_two_diff",
    "dd_two_prod",
    "dd_add",
    "dd_sub",
    "dd_mul",
    "dd_div",
    "dd_sqrt",
    "dd_is_valid",
    "dd_eq",
    "dd_eq_f64",
    "dd_lt_f64",
]


@intrinsic
def _llvm_fma(typingctx, x, y, z):
    """``x * y + z`` with one rounding, through LLVM's ``llvm.fma.f64``."""
    if not all(isinstance(arg, types.Float) for arg in (x, y, z)):
        return None
    signature = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, sig, args):
        double = ir.DoubleType()
        function_type = ir.FunctionType(double, [double, double, double])
        function = cgutils.get_or_insert_function(builder.module, function_type, "llvm.fma.f64")
        converted = [
            context.cast(builder, value, from_type, types.float64)
            for value, from_type in zip(args, sig.args)
        ]
        return builder.call(function, converted)

    return signature, codegen


def _fma_python(x, y, z):
    """Fused multiply-add with exact rational arithmetic when compilation is disabled."""
    x = float(x)
    y = float(y)
    z = float(z)
    if math.isnan(x) or math.isnan(y) or math.isnan(z):
        return math.nan
    product_sign = math.copysign(1.0, x) * math.copysign(1.0, y)
    if math.isinf(x) or math.isinf(y):
        if x == 0.0 or y == 0.0:
            return math.nan
        if math.isinf(z) and math.copysign(1.0, z) != product_sign:
            return math.nan
        return math.copysign(math.inf, product_sign)
    if math.isinf(z):
        return z
    exact = Fraction(x) * Fraction(y) + Fraction(z)
    if exact == 0:
        # Round-to-nearest cancellation gives +0. Only adding two negative
        # zeros gives -0; a nonzero negative exact result rounds with its sign.
        negative_zeros = (
            (x == 0.0 or y == 0.0)
            and product_sign < 0.0
            and z == 0.0
            and math.copysign(1.0, z) < 0.0
        )
        return -0.0 if negative_zeros else 0.0
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


if numba_config.DISABLE_JIT:
    fma = _fma_python

else:

    @cached_njit
    def fma(x, y, z):
        """Fused multiply-add: the float64 nearest ``x * y + z``, rounded once.

        Parameters
        ----------
        x, y, z
            float64 operands.

        Returns
        -------
        float
            ``x * y + z`` with a single rounding.
        """
        return _llvm_fma(x, y, z)


@cached_njit
def dd_fast_two_sum(a, b):
    """Fast2Sum: ``s + e == a + b`` exactly when ``|a| >= |b|``.

    Parameters
    ----------
    a, b
        float64 operands with ``|a| >= |b|``; the ordering is not checked.

    Returns
    -------
    tuple of float
        ``(s, e)``, the rounded sum and its rounding error.
    """
    s = a + b
    z = s - a
    return s, b - z


@cached_njit
def dd_two_sum(a, b):
    """2Sum: ``s + e == a + b`` exactly, with no ordering requirement.

    Parameters
    ----------
    a, b
        float64 operands.

    Returns
    -------
    tuple of float
        ``(s, e)``, the rounded sum and its rounding error.
    """
    s = a + b
    aa = s - b
    bb = s - aa
    da = a - aa
    db = b - bb
    return s, da + db


@cached_njit
def dd_two_diff(a, b):
    """2Sum on ``a - b``: ``s + e == a - b`` exactly.

    Parameters
    ----------
    a, b
        float64 operands.

    Returns
    -------
    tuple of float
        ``(s, e)``, the rounded difference and its rounding error.
    """
    s = a - b
    aa = s + b
    bb = s - aa
    da = a - aa
    db = b + bb
    return s, da - db


@cached_njit
def dd_two_prod(a, b):
    """2Prod: exact product decomposition when neither word overflows or underflows.

    Parameters
    ----------
    a, b
        float64 operands.

    Returns
    -------
    tuple of float
        ``(p, e)`` with ``p = fl(a * b)`` and ``e = fma(a, b, -p)``, so
        ``p + e == a * b`` exactly in that range.
    """
    p = a * b
    return p, fma(a, b, -p)


@cached_njit
def dd_add(a_hi, a_lo, b_hi, b_lo):
    """Double-double sum: Algorithm 6 of Joldes, Muller and Popescu (module References).

    Parameters
    ----------
    a_hi, a_lo, b_hi, b_lo
        High and low words of the two operands.

    Returns
    -------
    tuple of float
        ``(hi, lo)`` of ``a + b``.
    """
    sh, sl = dd_two_sum(a_hi, b_hi)
    th, tl = dd_two_sum(a_lo, b_lo)
    c = sl + th
    vh, vl = dd_fast_two_sum(sh, c)
    w = tl + vl
    return dd_fast_two_sum(vh, w)


@cached_njit
def dd_sub(a_hi, a_lo, b_hi, b_lo):
    """Double-double difference, Algorithm 6 applied to ``a + (-b)``.

    Parameters
    ----------
    a_hi, a_lo, b_hi, b_lo
        High and low words of the two operands.

    Returns
    -------
    tuple of float
        ``(hi, lo)`` of ``a - b``.
    """
    sh, sl = dd_two_diff(a_hi, b_hi)
    th, tl = dd_two_diff(a_lo, b_lo)
    c = sl + th
    vh, vl = dd_fast_two_sum(sh, c)
    w = tl + vl
    return dd_fast_two_sum(vh, w)


@cached_njit
def dd_mul(a_hi, a_lo, b_hi, b_lo):
    """Double-double product: Algorithm 12 of Joldes, Muller and Popescu (module References).

    Parameters
    ----------
    a_hi, a_lo, b_hi, b_lo
        High and low words of the two operands.

    Returns
    -------
    tuple of float
        ``(hi, lo)`` of ``a * b``.
    """
    ch, cl1 = dd_two_prod(a_hi, b_hi)
    tl0 = a_lo * b_lo
    tl1 = fma(a_hi, b_lo, tl0)
    cl2 = fma(a_lo, b_hi, tl1)
    cl3 = cl1 + cl2
    return dd_fast_two_sum(ch, cl3)


@cached_njit
def dd_div(a_hi, a_lo, b_hi, b_lo):
    """Double-double quotient in reciprocal-then-multiply form.

    Parameters
    ----------
    a_hi, a_lo
        High and low words of the dividend.
    b_hi, b_lo
        High and low words of the divisor.

    Returns
    -------
    tuple of float
        ``(hi, lo)`` of ``a / b``, accurate to roughly float64 precision
        only (see Notes).

    Raises
    ------
    ZeroDivisionError
        If ``b_hi`` is zero, with or without compilation. A valid nonzero
        double-double always has a nonzero high word.

    Notes
    -----
    The float64 reciprocal ``th`` of ``b`` is corrected by the residual
    ``1 - b*th`` and multiplied into ``a``. The residual's product ``b_hi*th``
    is rounded to float64 before the subtraction (no fused multiply-add),
    which discards the part of the residual the correction needs, so the
    sampled quotient errors are near ``2**-53``, not double-double precision.
    This is a sampled observation, not an all-input error bound.
    """
    th = 1.0 / b_hi
    rh = 1.0 - b_hi * th
    rl = -(b_lo * th)
    eh, el = dd_fast_two_sum(rh, rl)
    # (eh, el) * th, a double-double times a float64.
    dh, dl1 = dd_two_prod(eh, th)
    dl3 = fma(el, th, dl1)
    dh, dl = dd_fast_two_sum(dh, dl3)
    # (dh, dl) + th, a double-double plus a float64.
    mh, ml = dd_two_sum(dh, th)
    mv = dl + ml
    mh, ml = dd_fast_two_sum(mh, mv)
    return dd_mul(a_hi, a_lo, mh, ml)


@cached_njit
def dd_sqrt(a_hi, a_lo):
    """Double-double square root by one Newton step on ``1 / sqrt(hi)``.

    Parameters
    ----------
    a_hi, a_lo
        High and low words of the operand.

    Returns
    -------
    tuple of float
        ``(hi, lo)`` of ``sqrt(a)``. A negative value (``a_hi < 0``, or
        ``a_hi == 0`` with ``a_lo < 0``) gives NaN in both words, and an
        exact zero gives ``(0.0, 0.0)``.
    """
    if a_hi < 0.0 or (a_hi == 0.0 and a_lo < 0.0):
        return math.nan, math.nan
    if a_hi == 0.0 and a_lo == 0.0:
        return 0.0, 0.0
    x = 1.0 / math.sqrt(a_hi)
    y = a_hi * x
    yy_hi, yy_lo = dd_two_prod(y, y)
    r_hi, _ = dd_sub(a_hi, a_lo, yy_hi, yy_lo)
    return dd_two_sum(y, r_hi * (x * 0.5))


@cached_njit
def _no_overlap(a, b):
    """Whether ``b`` lies below the last bit of ``a`` (Joldes et al. 2017, Def. 1.4)."""
    if a == 0.0 or not math.isfinite(a):
        return math.isfinite(a) and b == 0.0
    mantissa, exponent = math.frexp(a)
    if abs(a) < 2.2250738585072014e-308:  # subnormal
        return b == 0.0
    if b == 0.0:
        return True
    # frexp gives a = m * 2**e with 0.5 <= |m| < 1, so the IEEE biased
    # exponent is e + 1022 and a power of two has |m| == 0.5.
    biased_exponent = exponent + 1022
    power_of_two = abs(mantissa) == 0.5
    if power_of_two and math.copysign(1.0, a) != math.copysign(1.0, b):
        offset = 1077
    else:
        offset = 1076
    limit = math.ldexp(1.0, biased_exponent - offset)
    magnitude = abs(b)
    if magnitude < limit:
        return True
    if magnitude == limit:
        # The last significand bit of ``a`` is even exactly when ``a`` divided
        # by its unit in the last place is an even integer.
        ulp_scaled = math.ldexp(abs(mantissa), 53)
        return ulp_scaled % 2.0 == 0.0
    return False


@cached_njit
def dd_is_valid(a_hi, a_lo):
    """Whether both words are finite and their exact sum rounds to the high word.

    Parameters
    ----------
    a_hi, a_lo
        High and low words.

    Returns
    -------
    bool
        True when both words are finite and ``a_lo`` does not overlap
        ``a_hi`` (Definition 1.4 of Joldes, Muller and Popescu; module
        References).
    """
    return math.isfinite(a_hi) and math.isfinite(a_lo) and _no_overlap(a_hi, a_lo)


@cached_njit
def dd_eq(a_hi, a_lo, b_hi, b_lo):
    """Equality of two double-doubles; any NaN word compares unequal.

    Parameters
    ----------
    a_hi, a_lo, b_hi, b_lo
        High and low words of the two operands.

    Returns
    -------
    bool
        False if any of the four words is NaN. Otherwise two valid values
        are equal when both words are; two invalid values compare equal to
        each other and unequal to any valid value.
    """
    a_valid = dd_is_valid(a_hi, a_lo)
    b_valid = dd_is_valid(b_hi, b_lo)
    if (
        a_valid != b_valid
        or math.isnan(a_hi)
        or math.isnan(a_lo)
        or math.isnan(b_hi)
        or math.isnan(b_lo)
    ):
        return False
    if a_valid:
        return a_hi == b_hi and a_lo == b_lo
    return True


@cached_njit
def dd_eq_f64(a_hi, a_lo, value):
    """Whether a double-double equals a float64 exactly.

    Parameters
    ----------
    a_hi, a_lo
        High and low words.
    value
        float64 to compare with.

    Returns
    -------
    bool
        ``a_hi == value and a_lo == 0.0``.
    """
    return a_hi == value and a_lo == 0.0


@cached_njit
def dd_lt_f64(a_hi, a_lo, value):
    """Whether a double-double is strictly below a float64; NaN compares false.

    Parameters
    ----------
    a_hi, a_lo
        High and low words.
    value
        float64 to compare with.

    Returns
    -------
    bool
        True when ``a_hi < value``, or ``a_hi == value`` and ``a_lo < 0``.
    """
    if a_hi < value:
        return True
    if a_hi == value:
        return a_lo < 0.0
    return False
