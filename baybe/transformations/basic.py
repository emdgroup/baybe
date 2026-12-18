"""Basic transformations."""

from __future__ import annotations

import gc
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from attrs import Factory, define, field, fields
from attrs.validators import gt, is_callable
from typing_extensions import override

from baybe.serialization import (
    block_deserialization_hook,
    block_serialization_hook,
    converter,
)
from baybe.serialization.core import _TYPE_FIELD
from baybe.settings import active_settings
from baybe.transformations.base import (
    MonotonicTransformation,
    TensorCallable,
    Transformation,
    _image_equals_codomain,
)
from baybe.utils.dataframe import to_tensor
from baybe.utils.interval import Interval
from baybe.utils.validation import finite_float

if TYPE_CHECKING:
    from botorch.acquisition.objective import ScalarizedPosteriorTransform
    from torch import Tensor


@define(frozen=True)
class CustomTransformation(Transformation):
    """Apply a user-defined torch callable to the input tensor.

    The callable is applied to the whole tensor; valid inputs and outputs depend on
    it. Codomain and image calculations raise ``NotImplementedError``.
    """

    function: TensorCallable = field(validator=is_callable())
    """The callable accepting an input tensor and returning the transformed tensor."""

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        raise NotImplementedError(
            "Custom transformations do not provide details about their codomain."
        )

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return self.function(x)


@define(frozen=True)
class IdentityTransformation(MonotonicTransformation):
    """Return input values unchanged: :math:`f(x) = x`."""

    def to_botorch_posterior_transform(self) -> ScalarizedPosteriorTransform:
        """Convert to BoTorch posterior transform.

        Returns:
            The representation of the transform as BoTorch posterior transform.
        """
        return AffineTransformation().to_botorch_posterior_transform()

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return x

    @override
    def __or__(self, other: Any) -> Transformation:
        if isinstance(other, Transformation):
            return other
        return NotImplemented

    if TYPE_CHECKING:

        @override
        def negate(self) -> AffineTransformation: ...


@define(frozen=True, init=False)
class ClampingTransformation(MonotonicTransformation):
    r"""Limit input values to a specified interval.

    Computes :math:`f(x) = \min(\max(x, l), u)`, where :math:`l` and :math:`u` are
    the lower and upper bounds. Values inside remain unchanged; an omitted bound
    leaves that side unbounded.
    """

    cutoffs: Interval = field(converter=Interval.create)  # type: ignore[misc]
    """The inclusive interval to which inputs are clamped."""

    def __init__(self, min: float | None = None, max: float | None = None) -> None:
        if min is None and max is None:
            raise ValueError("At least one cutoff value must be specified.")
        self.__attrs_init__(cutoffs=Interval(min, max))

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return x.clamp(*self.cutoffs.to_tuple())


@define(frozen=True, init=False)
class AffineTransformation(MonotonicTransformation):
    r"""Scale input values by a factor and add a constant shift.

    Computes :math:`f(x) = a \cdot x + b`, where :math:`a` is the scale factor and
    :math:`b` is the shift. When constructed with ``shift_first=True``, the
    transformation computes :math:`a \cdot (x + b)` instead.
    """

    # https://github.com/python-attrs/attrs/issues/1462
    __hash__ = object.__hash__

    factor: float = field(default=1.0, converter=float, validator=finite_float)
    """The multiplicative factor of the transformation."""

    shift: float = field(default=0.0, converter=float, validator=finite_float)
    """The constant shift of the transformation."""

    def __init__(
        self,
        factor: float = 1.0,
        shift: float = 0.0,
        *,
        shift_first: bool = False,
    ) -> None:
        if shift_first:
            shift = shift * factor
            if not np.isfinite(shift):
                raise OverflowError("The transformation produces infinite values.")
        self.__attrs_init__(factor=factor, shift=shift)

    @override
    def __eq__(self, other: Any, /) -> bool:
        if isinstance(other, IdentityTransformation):
            # An affine transformation without shift and scaling is effectively an
            # identity transformation
            return self.factor == 1.0 and self.shift == 0.0
        if isinstance(other, AffineTransformation):
            # TODO: https://github.com/python-attrs/attrs/issues/1452
            return self.factor == other.factor and self.shift == other.shift
        return NotImplemented

    def to_botorch_posterior_transform(self) -> ScalarizedPosteriorTransform:
        """Convert to BoTorch posterior transform.

        Returns:
            The representation of the transform as BoTorch posterior transform.
        """
        import torch
        from botorch.acquisition.objective import ScalarizedPosteriorTransform

        dtype = active_settings.DTypeFloatTorch
        return ScalarizedPosteriorTransform(
            weights=torch.tensor([self.factor], dtype=dtype),
            offset=torch.tensor(self.shift, dtype=dtype).item(),
        )

    @classmethod
    def from_values_mapped_to_unit_interval(
        cls, mapped_to_zero: float, mapped_to_one: float
    ) -> AffineTransformation:
        """Create an affine transform by specifying reference values mapped to 0/1.

        Args:
            mapped_to_zero: The input value that will be mapped to zero.
            mapped_to_one: The input value that will be mapped to one.

        Returns:
            An affine transformation calibrated to map the specified values to the
            unit interval.

        Example:
            >>> import torch
            >>> from baybe.transformations import AffineTransformation as AffineT
            >>> t1 = AffineT.from_values_mapped_to_unit_interval(3, 7)
            >>> t2 = AffineT.from_values_mapped_to_unit_interval(7, 3)
            >>> t1(torch.tensor([3, 7]))
            tensor([0., 1.])
            >>> t2(torch.tensor([3, 7]))
            tensor([1., 0.])
        """
        return AffineTransformation(
            shift=-mapped_to_zero,
            factor=1 / (mapped_to_one - mapped_to_zero),
            shift_first=True,
        )

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        # Avoid 0 * inf while preserving NaN inputs.
        if self.factor == 0.0:
            transformed = x.new_full(x.shape, fill_value=self.shift)
            return transformed.where(~x.isnan(), x)

        return x * self.factor + self.shift

    if TYPE_CHECKING:

        @override
        def negate(self) -> AffineTransformation: ...


@_image_equals_codomain
@define(frozen=True)
class TwoSidedAffineTransformation(Transformation):
    r"""Apply separate linear slopes on either side of a midpoint.

    .. math::
        f(x) = \begin{cases}
            s_l \cdot (x - m) & x < m \\
            s_r \cdot (x - m) & x \geq m
        \end{cases}

    Here :math:`s_l`, :math:`s_r`, and :math:`m` are the left slope, right slope,
    and midpoint. Both segments meet at :math:`f(m) = 0`.
    """

    slope_left: float = field(converter=float, validator=finite_float)
    """The slope of the affine segment to the left of the midpoint."""

    slope_right: float = field(converter=float, validator=finite_float)
    """The slope of the affine segment to the right of the midpoint."""

    midpoint: float = field(default=0.0, converter=float, validator=finite_float)
    """The input value where both affine segments meet at output zero."""

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        interval = Interval.create(interval)

        image_lower = self(to_tensor(interval.lower)).item()
        image_upper = self(to_tensor(interval.upper)).item()
        min_val, max_val = sorted([image_lower, image_upper])
        if interval.contains(self.midpoint):
            return Interval(min(0, min_val), max(0, max_val))
        else:
            return Interval(min_val, max_val)

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        import torch

        # Note: the if conditions handle the problematic cases where input contains
        #  infinity (to avoid 0 * inf)
        mid = self.midpoint
        transformed = torch.where(
            x < mid,
            (x - mid) * sl if (sl := self.slope_left) else x.new_zeros(x.shape),
            (x - mid) * sr if (sr := self.slope_right) else x.new_zeros(x.shape),
        )
        return transformed.where(~x.isnan(), x)


@_image_equals_codomain
@define(frozen=True)
class BellTransformation(Transformation):
    r"""Map input values to a Gaussian bell-shaped score around a center point.

    .. math::
        f(x) = \exp\!\left[-\frac{1}{2}\left(\frac{x - c}{\sigma}\right)^2\right]

    Output is 1 at the center point :math:`c` and decreases symmetrically toward
    zero. A larger width parameter :math:`\sigma` gives a broader bell.
    """

    center: float = field(default=0.0, converter=float, validator=finite_float)
    """The center point of the bell curve."""

    sigma: float = field(
        default=1.0, converter=float, validator=[finite_float, gt(0.0)]
    )
    """The positive width parameter, interpreted as a Gaussian standard deviation."""

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        interval = Interval.create(interval)

        image_lower = self(to_tensor(interval.lower)).item()
        image_upper = self(to_tensor(interval.upper)).item()
        if interval.contains(self.center):
            return Interval(min(image_lower, image_upper), 1)
        else:
            return Interval(*sorted([image_lower, image_upper]))

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return x.sub(self.center).div(self.sigma).pow(2.0).div(2.0).neg().exp()


@_image_equals_codomain
@define(frozen=True)
class AbsoluteTransformation(Transformation):
    r"""Return distance from zero: :math:`f(x) = \lvert x \rvert`."""

    _transformation: Transformation = field(
        factory=lambda: TwoSidedAffineTransformation(slope_left=-1, slope_right=1),
        init=False,
        repr=False,
    )
    """Internal transformation object handling the operations."""

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        return self._transformation.get_codomain(interval)

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return self._transformation(x)


@_image_equals_codomain
@define(frozen=True)
class TriangularTransformation(Transformation):
    r"""Map input values to a triangular score with a maximum of one at the peak.

    .. math::
        f(x) = \begin{cases}
            \frac{x - l}{p - l} & l \leq x < p \\
            \frac{u - x}{u - p} & p \leq x \leq u \\
            0 & \text{otherwise}
        \end{cases}

    Here :math:`l < p < u` are the lower cutoff, peak, and upper cutoff; both
    cutoffs must be finite.
    """

    # TODO[typing]: https://github.com/python-attrs/attrs/issues/1435
    cutoffs: Interval = field(converter=Interval.create)  # type: ignore[misc]
    """The cutoff values where the transformation reaches zero."""

    peak: float = field(
        default=Factory(lambda self: self.cutoffs.center, takes_self=True),
        converter=float,
    )
    """The peak location of the transformation. By default, centered between cutoffs."""

    _transformation: Transformation = field(init=False, repr=False)
    """Internal transformation object handling the operations."""

    def __attrs_post_init__(self) -> None:
        # We use post-init here to ensure the attribute validators run first,
        # since otherwise the validators of the transformation object created here
        # would be executed first, raising difficult-to-interpret errors

        slope_left = 1 / self.margins[0]
        slope_right = -1 / self.margins[1]
        if np.isinf([slope_left, slope_right]).any():
            raise OverflowError(
                "The triangular transformation could not be initialized because "
                "the cutoffs are too close to the peak, leading to numerical overflow "
                "when computing the slopes."
            )
        t = (
            TwoSidedAffineTransformation(
                slope_left=1 / self.margins[0],
                slope_right=-1 / self.margins[1],
                midpoint=self.peak,
            )
            + 1
        ).clamp(min=0)
        object.__setattr__(self, "_transformation", t)

    @cutoffs.validator
    def _validate_cutoffs(self, _, cutoffs: Interval) -> None:
        if not cutoffs.is_bounded:
            raise ValueError(
                "The cutoffs of the transformation must be bounded. "
                f"Given cutoffs: {cutoffs.to_tuple()}."
            )

    @peak.validator
    def _validate_peak(self, _, peak: float) -> None:
        if not (self.cutoffs.lower < peak < self.cutoffs.upper):
            raise ValueError(
                f"The peak of the transformation must be located strictly between the "
                f"specified cutoff values. Given peak location: {peak}. "
                f"Given cutoffs: {self.cutoffs.to_tuple()}."
            )

    @property
    def margins(self) -> tuple[float, float]:
        """The left and right margin denoting the width of the triangle."""
        return self.peak - self.cutoffs.lower, self.cutoffs.upper - self.peak

    @classmethod
    def from_margins(
        cls, peak: float, margins: Sequence[float]
    ) -> TriangularTransformation:
        """Create a triangular transformation from a peak location and margins."""
        if len(margins) != 2:
            raise ValueError(
                "The margins must be provided as a sequence of two values."
            )
        return cls(peak=peak, cutoffs=Interval(peak - margins[0], peak + margins[1]))

    @classmethod
    def from_width(cls, peak: float, width: float) -> TriangularTransformation:
        """Create a triangular transformation from a peak location and width."""
        return cls.from_margins(peak, (width / 2, width / 2))

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        return self._transformation.get_codomain(interval)

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return self._transformation(x)


@_image_equals_codomain
@define(frozen=True)
class LogarithmicTransformation(MonotonicTransformation):
    r"""Take the natural logarithm of input values.

    Computes :math:`f(x) = \ln(x)` (base :math:`e`), increasing for :math:`x > 0` while
    compressing large magnitudes. Zero gives negative infinity; negative inputs
    give ``NaN``.
    """

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return x.log()

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        # Everything smaller than zero does not extend the codomain but gives NaN
        interval = Interval.create(interval)
        return super().get_codomain(interval.clamp(min=0.0))


@define(frozen=True)
class ExponentialTransformation(MonotonicTransformation):
    r"""Apply the natural exponential function.

    Computes :math:`f(x) = \exp(x) = e^x`, increasing and mapping zero to one.
    Extreme inputs can overflow to infinity or underflow to zero.
    """

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        return x.exp()


@_image_equals_codomain
@define(frozen=True)
class PowerTransformation(Transformation):
    r"""Raise input values to a specified exponent.

    Computes :math:`f(x) = x^n`. Non-integer exponents require non-negative inputs,
    otherwise raising ``RuntimeError``.
    """

    exponent: int = field(converter=float, validator=finite_float)
    """The finite exponent; integer and non-integer values are supported."""

    @override
    def get_codomain(self, interval: Interval | None = None, /) -> Interval:
        interval = Interval.create(interval)

        # Negative inputs are outside the domain of non-integer powers
        if not (int(self.exponent) == self.exponent):
            interval = interval.clamp(min=0.0)

        # The power is monotonic on either side of zero, so the extreme values are
        # attained at the interval ends or approached at zero. Zero is evaluated as
        # signed zero to obtain the correct one-sided limits for negative exponents.
        lower, upper = interval.to_tuple()
        points = [0.0 if lower == 0 else lower, -0.0 if upper == 0 else upper]
        if lower < 0 < upper:
            points += [-0.0, 0.0]
        values = [self(to_tensor(p)).item() for p in points]
        return Interval(min(values), max(values))

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        if not (int(self.exponent) == self.exponent) and (x < 0).any():
            raise RuntimeError(
                "For non-integer exponents, the provided input tensor must contain "
                "non-negative elements only."
            )
        transformed = x.pow(self.exponent)
        if self.exponent == 0:
            return transformed.where(~x.isnan(), x)
        return transformed


@define(frozen=True, init=False)
class SigmoidTransformation(MonotonicTransformation):
    r"""Map input values to a logistic S-shaped score.

    .. math::
        f(x) = \frac{1}{1 + e^{-4s(x - c)}}

    Here :math:`c` is the center point where the output crosses 0.5 and :math:`s` is
    the slope of the curve at that point, i.e. :math:`f'(c) = s`. Zero slope gives
    0.5 for all finite inputs; larger :math:`\lvert s \rvert` sharpens the transition.
    """

    center: float = field(default=0.0, converter=float)
    """The center of the sigmoid function, where it crosses 0.5."""

    slope: float = field(default=0.25, converter=float)
    """The slope of the sigmoid function at its center."""

    def __init__(
        self,
        center: float = 0.0,
        *args: float,
        slope: float | None = None,
        steepness: float | None = None,
    ) -> None:
        slope_name = fields(type(self)).slope.alias

        # >>>>>>>>>> Deprecation
        # A second positional argument used to denote the steepness
        if args:
            if len(args) > 1:
                raise TypeError(
                    f"'{type(self).__name__}' accepts at most two positional "
                    f"arguments. Given: {len(args) + 1}."
                )
            if steepness is not None:
                raise TypeError(
                    "Got multiple values for the deprecated 'steepness' argument."
                )
            steepness = args[0]

        if steepness is not None:
            if slope is not None:
                raise ValueError(
                    f"Cannot specify both '{slope_name}' and the deprecated "
                    f"'steepness'."
                )
            warnings.warn(
                f"The 'steepness' argument of '{type(self).__name__}' (passed by "
                f"keyword or as second positional argument) is deprecated. Use the "
                f"keyword argument '{slope_name}' instead. The provided value is "
                f"converted to '{slope_name} = -steepness / 4' to preserve the "
                f"transformation behavior.",
                DeprecationWarning,
                stacklevel=2,
            )
            slope = -float(steepness) / 4
        # <<<<<<<<<< Deprecation

        self.__attrs_init__(center=center, slope=0.25 if slope is None else slope)

    # >>>>>>>>>> Deprecation
    @property
    def steepness(self) -> float:
        """Deprecated! The legacy steepness, equal to ``-4 * slope``."""
        slope_name = fields(type(self)).slope.alias
        warnings.warn(
            f"The 'steepness' attribute of '{type(self).__name__}' is deprecated. "
            f"Use '{slope_name}' instead, which relates to it via "
            f"'steepness = -4 * {slope_name}'.",
            DeprecationWarning,
            stacklevel=2,
        )
        return -4 * self.slope

    # <<<<<<<<<< Deprecation

    @classmethod
    def from_anchors(cls, anchors: Sequence[Sequence[float]]) -> SigmoidTransformation:
        """Create a sigmoid transformation from two anchor points.

        Args:
            anchors: The anchor points defining the sigmoid transformation.
                Must be convertible to two pairs of floats, where each pair represents
                an anchor point through which the sigmoid curve passes.

        Raises:
            ValueError: If the input given as anchors does not represent two points.
            ValueError: If the y-coordinates of the anchors are not in the unit
                interval.
            ValueError: If the anchor points share an x- or a y-coordinate.

        Returns:
            A sigmoid transformation passing through the specified anchor points.

        Example:
            >>> import torch
            >>> p1 = (-2, 0.1)
            >>> p2 = (5, 0.6)
            >>> t = SigmoidTransformation.from_anchors([p1, p2])
            >>> out = t(torch.tensor([p1[0], p2[0]]))
            >>> assert torch.equal(out, torch.tensor([p1[1], p2[1]]))
        """
        import cattrs

        # Extract point coordinates from the input
        try:
            anchors = cattrs.structure(
                anchors, tuple[tuple[float, float], tuple[float, float]]
            )
        except cattrs.IterableValidationError as ex:
            raise ValueError(
                f"The specified anchor point argument must be convertible to two "
                f"pairs of floats. Given: {anchors}"
            ) from ex
        (x1, y1), (x2, y2) = anchors

        if not ((0.0 < y1 < 1.0) and (0.0 < y2 < 1.0)):
            raise ValueError(
                f"The y-coordinates of the anchor points must be in the open "
                f"interval (0, 1). Given: {y1=} and {y2=}."
            )
        if x1 == x2:
            raise ValueError(
                f"The x-coordinates of the anchor points must be distinct. "
                f"Given: {x1=} and {x2=}."
            )
        if y1 == y2:
            raise ValueError(
                f"The y-coordinates of the anchor points must be distinct. "
                f"Given: {y1=} and {y2=}."
            )

        logit1 = np.log(y1 / (1 - y1))
        logit2 = np.log(y2 / (1 - y2))
        slope = (logit2 - logit1) / (4 * (x2 - x1))
        center = x1 - logit1 / (4 * slope)
        return SigmoidTransformation(center=center, slope=slope)

    @override
    def __call__(self, x: Tensor, /) -> Tensor:
        import torch

        z = 4 * self.slope * (x - self.center)

        # For zero slope, map infinite inputs to the center to avoid 0 * inf = NaN.
        # Masking (rather than returning a constant) preserves the autograd
        # connection, floating-point output, and NaN propagation.
        if self.slope == 0.0:
            z = torch.where(torch.isinf(x), torch.zeros_like(z), z)

        # NOTE: `torch.sigmoid(z)` is defined as `1 / (1 + exp(-z))`
        return torch.sigmoid(z)


@converter.register_structure_hook
def _(dct, _) -> ClampingTransformation:
    cutoffs = Interval(**dct["cutoffs"])
    return ClampingTransformation(*cutoffs.to_tuple())


# >>>>>>>>>> Deprecation
_sigmoid_structure_hook = converter.get_structure_hook(SigmoidTransformation)


@converter.register_structure_hook
def _structure_sigmoid_with_legacy_steepness(
    dct: dict[str, Any], cls: type
) -> SigmoidTransformation:
    """Structure a sigmoid transformation, converting legacy ``steepness``."""
    dct = dict(dct)
    if "steepness" not in dct:
        return _sigmoid_structure_hook(dct, cls)

    # Let the regular hook reject mismatching type tags
    if dct.get(_TYPE_FIELD, cls.__name__) != cls.__name__:
        return _sigmoid_structure_hook(dct, cls)

    dct.pop(_TYPE_FIELD, None)
    return SigmoidTransformation(**dct)


# <<<<<<<<<< Deprecation


# Prevent (de-)serialization of custom transformations
converter.register_unstructure_hook(CustomTransformation, block_serialization_hook)
converter.register_structure_hook(CustomTransformation, block_deserialization_hook)


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
