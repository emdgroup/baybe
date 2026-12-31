"""Custom exceptions and warnings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame

##### Warnings #####


class InputDataTypeWarning(UserWarning):
    """An input has unexpected data type."""


class UnusedObjectWarning(UserWarning):
    """
    A method or function was called with undesired arguments which indicates an
    unintended user fault.
    """


class MinimumCardinalityViolatedWarning(UserWarning):
    """Minimum cardinality constraints are violated."""


class KernelCompositionWarning(UserWarning):
    """A kernel is combined with a separate kernel for additional inputs."""


##### Exceptions #####


class IncompatibilityError(Exception):
    """Incompatible components are used together."""


class DataFrameBackendError(TypeError):
    """A dataframe uses a backend different from the expected one."""


class InvalidRowsError(ValueError):
    """An input dataframe contains invalid rows."""

    def __init__(self, message: str, invalid_rows: IntoDataFrame) -> None:
        super().__init__(message)
        self.invalid_rows = invalid_rows


class IncompatibleSearchSpaceError(IncompatibilityError):
    """
    A recommender is used with a search space that contains incompatible parts,
    e.g. a discrete recommender is used with a hybrid or continuous search space.
    """


class IncompatibleSurrogateError(IncompatibilityError):
    """An incompatible surrogate was selected."""


class IncompatibleAcquisitionFunctionError(IncompatibilityError):
    """An incompatible acquisition function was selected."""


class IncompatibleExplainerError(IncompatibilityError):
    """An explainer is incompatible with the data it is presented."""


class IncompatibleArgumentError(IncompatibilityError):
    """An incompatible argument was passed to a callable."""


class IncompatibleOverrideError(IncompatibilityError):
    """An override conflicts with another specification."""


class _UnsupportedSearchSpaceAttributeError(AttributeError):
    """Access to a blocked attribute on a reduced search space was attempted."""


class NonGaussianityError(Exception):
    """An operation assuming Gaussianity is attempted on a non-Gaussian distribution."""


class InfeasibilityError(Exception):
    """An optimization problem has no feasible solution."""


class NotEnoughPointsLeftError(Exception):
    """
    More recommendations are requested than there are viable parameter configurations
    left in the search space.
    """


class NoMCAcquisitionFunctionError(Exception):
    """
    A Monte Carlo acquisition function is required but an analytical acquisition
    function has been selected by the user.
    """


class EmptySearchSpaceError(Exception):
    """The created search space contains no parameters."""


class NoMeasurementsError(Exception):
    """A context expected measurements but none were available."""


class IncompleteMeasurementsError(Exception):
    """A context expected complete measurements but none were available."""


class NothingToSimulateError(Exception):
    """There is nothing to simulate because there are no testable configurations."""


class NothingToComputeError(Exception):
    """There is nothing to compute because there are no inputs or existing data."""


class NoRecommendersLeftError(Exception):
    """A recommender is requested by a meta recommender but there are no recommenders
    left.
    """


class NumericalUnderflowError(Exception):
    """A computation would lead to numerical underflow."""


class OptionalImportError(ImportError):
    """An attempt was made to import an optional but uninstalled dependency."""

    def __init__(
        self,
        *args: Any,
        name: str | None = None,
        path: str | None = None,
        group: str | None = None,
    ):
        super().__init__(*args, name=name, path=path)

        # If no message has been explicitly set, create it from the context
        # NOTE: `ImportError` only sets `msg` when exactly one positional argument is
        #   passed. Checking `msg` directly is not possible since the type stubs
        #   declare it as `str`, rendering the `None` check unreachable.
        if (len(args) != 1 or args[0] is None) and name is not None:
            group_str = f"`pip install 'baybe[{group}]'` or " if group else ""
            self.msg = (
                f"The requested functionality requires the optional "
                f"'{self.name}' package, which is currently not installed. "
                f"Please install the dependency and try again. "
                f"You can do so manually (e.g. `pip install {self.name}`) "
                f"or using an appropriate optional dependency group "
                f"(e.g. {group_str}`pip install 'baybe[extras]'`)."
            )


class DeprecationError(Exception):
    """Signals the use of a deprecated mechanism to the user, interrupting execution."""


class UnidentifiedSubclassError(Exception):
    """A specified subclass cannot be found in the given class hierarchy."""


class ModelNotTrainedError(Exception):
    """A prediction/transformation is attempted before the model has been trained."""


class UnmatchedAttributeError(Exception):
    """An attribute cannot be matched against a certain callable signature."""


class InvalidTargetValueError(Exception):
    """A target value was entered that is not in the target space."""


class NotAllowedError(Exception):
    """An operation was attempted that is not allowed in the current context."""


class UnsupportedEarlyFilteringError(Exception):
    """A constraint does not support early filtering with the given parameters."""


class InfiniteSpaceError(Exception):
    """An operation requires a finite search space but the space is infinite."""
