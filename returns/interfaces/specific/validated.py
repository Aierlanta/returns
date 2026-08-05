"""
An interface that represents an error-accumulating validation result.

Unlike :class:`~returns.interfaces.specific.result.ResultLikeN`,
this type accumulates errors under ``.apply`` while ``.bind`` still
short-circuits. It cannot extend ``DiverseFailableN`` because that
interface requires ``SwappableN``, whose ``double_swap_law`` is
violated by ``Validated``'s tuple wrapping in ``.swap``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, ClassVar, TypeVar, final

from typing_extensions import Never

from returns.interfaces import altable, equable, failable, unwrappable
from returns.primitives.asserts import assert_equal
from returns.primitives.hkt import KindN
from returns.primitives.laws import (
    Law,
    Law3,
    Lawful,
    LawSpecDef,
    law_definition,
)

if TYPE_CHECKING:
    from returns.result import Result  # noqa: WPS433
    from returns.validated import Validated  # noqa: WPS433

_FirstType = TypeVar('_FirstType')
_SecondType = TypeVar('_SecondType')
_ThirdType = TypeVar('_ThirdType')
_UpdatedType = TypeVar('_UpdatedType')

_ValidatedLikeType = TypeVar('_ValidatedLikeType', bound='ValidatedLikeN')

# New values:
_ValueType = TypeVar('_ValueType')
_ErrorType = TypeVar('_ErrorType')

# Unwrappable:
_FirstUnwrappableType = TypeVar('_FirstUnwrappableType')
_SecondUnwrappableType = TypeVar('_SecondUnwrappableType')

# Used in laws:
_NewFirstType = TypeVar('_NewFirstType')


@final
class _ValidatedLikeLawSpec(LawSpecDef):
    """
    Validated-like short-circuit laws.

    Similar to ``DiverseFailableN`` laws, but defined here because
    ``ValidatedLikeN`` cannot inherit ``DiverseFailableN``.
    """

    __slots__ = ()

    @law_definition
    def map_short_circuit_law(
        raw_value: _SecondType,
        container: 'ValidatedLikeN[_FirstType, _SecondType, _ThirdType]',
        function: Callable[[_FirstType], _NewFirstType],
    ) -> None:
        """Ensures that you cannot map a failure."""
        assert_equal(
            container.from_failure(raw_value),
            container.from_failure(raw_value).map(function),
        )

    @law_definition
    def bind_short_circuit_law(
        raw_value: _SecondType,
        container: 'ValidatedLikeN[_FirstType, _SecondType, _ThirdType]',
        function: Callable[
            [_FirstType],
            KindN['ValidatedLikeN', _NewFirstType, _SecondType, _ThirdType],
        ],
    ) -> None:
        """Ensures that you cannot bind a failure."""
        assert_equal(
            container.from_failure(raw_value),
            container.from_failure(raw_value).bind(function),
        )

    @law_definition
    def apply_short_circuit_law(
        raw_value: _SecondType,
        container: 'ValidatedLikeN[_FirstType, _SecondType, _ThirdType]',
        function: Callable[[_FirstType], _NewFirstType],
    ) -> None:
        """Ensures applying a successful function to a failure is a no-op."""
        wrapped_function = container.from_value(function)
        assert_equal(
            container.from_failure(raw_value),
            container.from_failure(raw_value).apply(wrapped_function),
        )

    @law_definition
    def alt_short_circuit_law(
        raw_value: _SecondType,
        container: 'ValidatedLikeN[_FirstType, _SecondType, _ThirdType]',
        function: Callable[[_SecondType], _NewFirstType],
    ) -> None:
        """Ensures that you cannot alt a success."""
        assert_equal(
            container.from_value(raw_value),
            container.from_value(raw_value).alt(function),
        )


class ValidatedLikeN(
    failable.FailableN[_FirstType, _SecondType, _ThirdType],
    altable.AltableN[_FirstType, _SecondType, _ThirdType],
    Lawful['ValidatedLikeN[_FirstType, _SecondType, _ThirdType]'],
):
    """
    Base types for types that look like ``Validated`` but cannot be unwrapped.

    Extends ``FailableN`` directly (not ``DiverseFailableN``) because
    ``DiverseFailableN`` requires ``SwappableN``, and ``Validated.swap``
    wraps values into 1-tuples which violates ``double_swap_law``.
    """

    __slots__ = ()

    _laws: ClassVar[Sequence[Law]] = (
        Law3(_ValidatedLikeLawSpec.map_short_circuit_law),
        Law3(_ValidatedLikeLawSpec.bind_short_circuit_law),
        Law3(_ValidatedLikeLawSpec.apply_short_circuit_law),
        Law3(_ValidatedLikeLawSpec.alt_short_circuit_law),
    )

    @abstractmethod
    def bind_validated(
        self: _ValidatedLikeType,
        function: Callable[
            [_FirstType],
            Validated[_UpdatedType, _SecondType],
        ],
    ) -> KindN[_ValidatedLikeType, _UpdatedType, _SecondType, _ThirdType]:
        """Runs ``Validated`` returning function over a container."""

    @abstractmethod
    def swap(
        self: _ValidatedLikeType,
    ) -> KindN[_ValidatedLikeType, _SecondType, _FirstType, _ThirdType]:
        """
        Swaps value and error types.

        Note that this does **not** obey ``SwappableN.double_swap_law``,
        because successful values are wrapped into a 1-tuple of errors.
        """

    @classmethod
    @abstractmethod
    def from_failure(
        cls: type[_ValidatedLikeType],
        inner_value: _UpdatedType,
    ) -> KindN[_ValidatedLikeType, _FirstType, _UpdatedType, _ThirdType]:
        """Unit method to create a failure from a single error value."""

    @classmethod
    @abstractmethod
    def from_result(
        cls: type[_ValidatedLikeType],
        inner_value: Result[_ValueType, _ErrorType],
    ) -> KindN[_ValidatedLikeType, _ValueType, _ErrorType, _ThirdType]:
        """Unit method to create new containers from a ``Result``."""

    @classmethod
    @abstractmethod
    def from_validated(
        cls: type[_ValidatedLikeType],
        inner_value: Validated[_ValueType, _ErrorType],
    ) -> KindN[_ValidatedLikeType, _ValueType, _ErrorType, _ThirdType]:
        """Unit method to create new containers from a ``Validated``."""


#: Type alias for kinds with two type arguments.
ValidatedLike2 = ValidatedLikeN[_FirstType, _SecondType, Never]

#: Type alias for kinds with three type arguments.
ValidatedLike3 = ValidatedLikeN[_FirstType, _SecondType, _ThirdType]


class UnwrappableValidated(
    ValidatedLikeN[_FirstType, _SecondType, _ThirdType],
    unwrappable.Unwrappable[_FirstUnwrappableType, _SecondUnwrappableType],
    equable.Equable,
):
    """
    Intermediate type with 5 type arguments for unwrappable validated.

    It is a raw type and should not be used directly.
    Use ``ValidatedBasedN`` instead.
    """

    __slots__ = ()


class ValidatedBasedN(
    UnwrappableValidated[
        _FirstType,
        _SecondType,
        _ThirdType,
        # Unwraps:
        _FirstType,
        'tuple[_SecondType, ...]',
    ],
):
    """
    Base type for real ``Validated`` types.

    Can be unwrapped. ``.failure()`` returns the accumulated error tuple.
    """

    __slots__ = ()


#: Type alias for kinds with two type arguments.
ValidatedBased2 = ValidatedBasedN[_FirstType, _SecondType, Never]

#: Type alias for kinds with three type arguments.
ValidatedBased3 = ValidatedBasedN[_FirstType, _SecondType, _ThirdType]
