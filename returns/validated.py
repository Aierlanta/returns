from abc import ABC
from collections.abc import Callable, Generator, Iterator
from functools import partial, wraps
from typing import (
    TYPE_CHECKING,
    Any,
    Never,
    TypeAlias,
    TypeVar,
    final,
    overload,
)

from typing_extensions import ParamSpec

from returns.interfaces.specific import validated as validated_interface
from returns.primitives.container import BaseContainer, container_equality
from returns.primitives.exceptions import UnwrapFailedError
from returns.primitives.hkt import Kind2, SupportsKind2

if TYPE_CHECKING:
    from returns.result import Result  # noqa: WPS433

# Definitions:
_ValueType_co = TypeVar('_ValueType_co', covariant=True)
_NewValueType = TypeVar('_NewValueType')
_ErrorType_co = TypeVar('_ErrorType_co', covariant=True)
_NewErrorType = TypeVar('_NewErrorType')

_FirstType = TypeVar('_FirstType')
_SecondType = TypeVar('_SecondType')
_FuncParams = ParamSpec('_FuncParams')


def _call_with_second(
    function: Callable[[_FirstType, _SecondType], _NewValueType],
    second_value: _SecondType,
    first_value: _FirstType,
) -> _NewValueType:
    """Helper for :meth:`~Validated.combine` currying."""
    return function(first_value, second_value)


def _curry_right(
    function: Callable[[_FirstType, _SecondType], _NewValueType],
) -> Callable[
    [_SecondType],
    Callable[[_FirstType], _NewValueType],
]:
    """Turns ``f(a, b)`` into ``lambda b: partial(f, b)`` style applicator."""
    return lambda second_value: partial(
        _call_with_second,
        function,
        second_value,
    )


def _starapply(
    function: Callable[..., _NewValueType],
) -> Callable[[tuple[Any, ...]], _NewValueType]:
    """Applies an N-ary function to a collected tuple of values."""
    return lambda collected_values: function(*collected_values)


class Validated(  # type: ignore[type-var]
    BaseContainer,
    SupportsKind2['Validated', _ValueType_co, _ErrorType_co],
    validated_interface.ValidatedBased2[_ValueType_co, _ErrorType_co],
    ABC,
):
    """
    Base class for :class:`~Invalid` and :class:`~Valid`.

    :class:`~Validated` does not have a public constructor.
    Use :func:`~Valid` and :func:`~Invalid` to construct the needed values.

    Unlike :class:`~returns.result.Result`, ``Validated`` accumulates errors
    when combining independent failures with :meth:`~Validated.apply`.
    :meth:`~Validated.bind` still short-circuits on the first failure.

    """

    __slots__ = ()
    __match_args__ = ('_inner_value',)

    _inner_value: _ValueType_co | tuple[_ErrorType_co, ...]

    #: Typesafe equality comparison with other `Validated` objects.
    equals = container_equality

    def swap(self) -> 'Validated[Any, Any]':
        """
        Swaps value and error types.

        Successful values become a single-error ``Invalid`` 1-tuple.
        Failure tuples become a successful ``Valid`` containing that tuple.

        .. code:: python

          >>> from returns.validated import Valid, Invalid
          >>> assert Valid(1).swap() == Invalid((1,))
          >>> assert Invalid((1, 2)).swap() == Valid((1, 2))

        """

    def map(
        self,
        function: Callable[[_ValueType_co], _NewValueType],
    ) -> 'Validated[_NewValueType, _ErrorType_co]':
        """
        Composes successful container with a pure function.

        .. code:: python

          >>> from returns.validated import Invalid, Valid

          >>> def mappable(string: str) -> str:
          ...      return string + 'b'

          >>> assert Valid('a').map(mappable) == Valid('ab')
          >>> assert Invalid(('a',)).map(mappable) == Invalid(('a',))

        """

    def apply(
        self,
        container: Kind2[
            'Validated',
            Callable[[_ValueType_co], _NewValueType],
            _ErrorType_co,
        ],
    ) -> 'Validated[_NewValueType, _ErrorType_co]':
        """
        Calls a wrapped function in a container on this container.

        When both containers are ``Invalid``, errors are concatenated
        left-to-right: ``self`` errors first, then ``container`` errors.

        .. code:: python

          >>> from returns.validated import Invalid, Valid

          >>> def applicable(string: str) -> str:
          ...      return string + 'b'

          >>> assert Valid('a').apply(Valid(applicable)) == Valid('ab')
          >>> assert Invalid(('a',)).apply(Valid(applicable)) == Invalid(('a',))

          >>> assert Valid('a').apply(Invalid((1,))) == Invalid((1,))
          >>> assert Invalid((1,)).apply(Invalid((2,))) == Invalid((1, 2))

        """

    def bind(
        self,
        function: Callable[
            [_ValueType_co],
            Kind2['Validated', _NewValueType, _ErrorType_co],
        ],
    ) -> 'Validated[_NewValueType, _ErrorType_co]':
        """
        Composes successful container with a function that returns a container.

        Short-circuits on ``Invalid``; does not accumulate bind errors.

        .. code:: python

          >>> from returns.validated import Validated, Valid, Invalid

          >>> def bindable(arg: str) -> Validated[str, str]:
          ...      if len(arg) > 1:
          ...          return Valid(arg + 'b')
          ...      return Invalid((arg + 'c',))

          >>> assert Valid('aa').bind(bindable) == Valid('aab')
          >>> assert Valid('a').bind(bindable) == Invalid(('ac',))
          >>> assert Invalid(('a',)).bind(bindable) == Invalid(('a',))

        """

    #: Alias for `bind_validated` method, it is the same as `bind` here.
    bind_validated = bind

    def alt(
        self,
        function: Callable[[_ErrorType_co], _NewErrorType],
    ) -> 'Validated[_ValueType_co, _NewErrorType]':
        """
        Composes failed container with a pure function to modify failures.

        On ``Invalid``, ``function`` is applied to each individual error.

        .. code:: python

          >>> from returns.validated import Invalid, Valid

          >>> def altable(arg: str) -> str:
          ...      return arg + 'b'

          >>> assert Valid('a').alt(altable) == Valid('a')
          >>> assert Invalid(('a', 'c')).alt(altable) == Invalid(('ab', 'cb'))

        """

    def lash(
        self,
        function: Callable[
            [tuple[_ErrorType_co, ...]],
            Kind2['Validated', _ValueType_co, _NewErrorType],
        ],
    ) -> 'Validated[_ValueType_co, _NewErrorType]':
        """
        Composes failed container with a function that returns a container.

        The function receives the full accumulated error tuple.

        .. code:: python

          >>> from returns.validated import Validated, Valid, Invalid

          >>> def lashable(errors: tuple[str, ...]) -> Validated[str, str]:
          ...      if len(errors) > 1:
          ...          return Valid(''.join(errors) + 'b')
          ...      return Invalid((errors[0] + 'c',))

          >>> assert Valid('a').lash(lashable) == Valid('a')
          >>> assert Invalid(('a',)).lash(lashable) == Invalid(('ac',))
          >>> assert Invalid(('a', 'a')).lash(lashable) == Valid('aab')

        """

    def __iter__(self) -> Iterator[_ValueType_co]:
        """API for :ref:`do-notation`."""
        yield self.unwrap()

    @classmethod
    def do(
        cls,
        expr: Generator[_NewValueType, None, None],
    ) -> 'Validated[_NewValueType, _NewErrorType]':
        """
        Allows working with unwrapped values of containers in a safe way.

        .. code:: python

          >>> from returns.validated import Validated, Invalid, Valid

          >>> assert Validated.do(
          ...     first + second
          ...     for first in Valid(2)
          ...     for second in Valid(3)
          ... ) == Valid(5)

          >>> assert Validated.do(
          ...     first + second
          ...     for first in Invalid(('a',))
          ...     for second in Valid(3)
          ... ) == Invalid(('a',))

        See :ref:`do-notation` to learn more.

        """
        try:
            return Validated.from_value(next(expr))
        except UnwrapFailedError as exc:
            return exc.halted_container  # type: ignore

    def value_or(
        self,
        default_value: _NewValueType,
    ) -> _ValueType_co | _NewValueType:
        """
        Get value or default value.

        .. code:: python

          >>> from returns.validated import Invalid, Valid
          >>> assert Valid(1).value_or(2) == 1
          >>> assert Invalid((1,)).value_or(2) == 2

        """

    def unwrap(self) -> _ValueType_co:
        """
        Get value or raise exception.

        .. code:: pycon
          :force:

          >>> from returns.validated import Invalid, Valid
          >>> assert Valid(1).unwrap() == 1

          >>> Invalid((1,)).unwrap()
          Traceback (most recent call last):
            ...
          returns.primitives.exceptions.UnwrapFailedError

        """

    def failure(self) -> tuple[_ErrorType_co, ...]:
        """
        Get failed value or raise exception.

        .. code:: pycon
          :force:

          >>> from returns.validated import Invalid, Valid
          >>> assert Invalid((1,)).failure() == (1,)

          >>> Valid(1).failure()
          Traceback (most recent call last):
            ...
          returns.primitives.exceptions.UnwrapFailedError

        """

    @classmethod
    def from_value(
        cls,
        inner_value: _NewValueType,
    ) -> 'Validated[_NewValueType, Any]':
        """
        One more value to create success unit values.

        .. code:: python

          >>> from returns.validated import Validated, Valid
          >>> assert Validated.from_value(1) == Valid(1)

        """
        return Valid(inner_value)

    @classmethod
    def from_failure(
        cls,
        inner_value: _NewErrorType,
    ) -> 'Validated[Any, _NewErrorType]':
        """
        Create a failure unit from a single error.

        Wraps the error into a 1-tuple so accumulation works uniformly.

        .. code:: python

          >>> from returns.validated import Validated, Invalid
          >>> assert Validated.from_failure(1) == Invalid((1,))

        """
        return Invalid((inner_value,))

    @classmethod
    def from_result(
        cls,
        inner_value: 'Result[_NewValueType, _NewErrorType]',
    ) -> 'Validated[_NewValueType, _NewErrorType]':
        """
        Creates a new ``Validated`` from an existing ``Result``.

        ``Success`` becomes ``Valid``.
        ``Failure``'s error is wrapped into a 1-tuple ``Invalid``.

        .. code:: python

          >>> from returns.result import Failure, Success
          >>> from returns.validated import Validated, Invalid, Valid
          >>> assert Validated.from_result(Success(1)) == Valid(1)
          >>> assert Validated.from_result(Failure(1)) == Invalid((1,))

        """
        from returns.pipeline import is_successful  # noqa: PLC0415

        if is_successful(inner_value):
            return Valid(inner_value.unwrap())
        return Invalid((inner_value.failure(),))

    @classmethod
    def from_validated(
        cls,
        inner_value: 'Validated[_NewValueType, _NewErrorType]',
    ) -> 'Validated[_NewValueType, _NewErrorType]':
        """
        Returns the same ``Validated`` instance it receives.

        .. code:: python

          >>> from returns.validated import Validated, Invalid, Valid
          >>> valid = Valid(1)
          >>> assert Validated.from_validated(valid) is valid
          >>> invalid = Invalid((1,))
          >>> assert Validated.from_validated(invalid) is invalid

        """
        return inner_value

    @classmethod
    def combine(
        cls,
        first: 'Validated[_FirstType, _ErrorType_co]',
        second: 'Validated[_SecondType, _ErrorType_co]',
        function: Callable[[_FirstType, _SecondType], _NewValueType],
    ) -> 'Validated[_NewValueType, _ErrorType_co]':
        """
        Combine two ``Validated`` values with a binary function.

        Uses applicative combination so independent failures accumulate.

        .. code:: python

          >>> from returns.validated import Validated, Valid, Invalid

          >>> assert Validated.combine(
          ...     Valid(1), Valid(2), lambda a, b: a + b,
          ... ) == Valid(3)
          >>> assert Validated.combine(
          ...     Invalid(('a',)), Invalid(('b',)), lambda a, b: a + b,
          ... ) == Invalid(('a', 'b'))

        """
        return first.apply(second.map(_curry_right(function)))

    @classmethod
    def combine_n(
        cls,
        containers: 'tuple[Validated[Any, _ErrorType_co], ...]',
        function: Callable[..., _NewValueType],
    ) -> 'Validated[_NewValueType, _ErrorType_co]':
        """
        Combine N ``Validated`` values with an N-ary function.

        Accumulates all errors if any containers are failures.

        .. code:: python

          >>> from returns.validated import Validated, Valid, Invalid

          >>> assert Validated.combine_n(
          ...     (Valid(1), Valid(2), Valid(3)),
          ...     lambda a, b, c: a + b + c,
          ... ) == Valid(6)
          >>> assert Validated.combine_n(
          ...     (Invalid(('a',)), Valid(2), Invalid(('c',))),
          ...     lambda a, b, c: a + b + c,
          ... ) == Invalid(('a', 'c'))

        """
        from returns.iterables import Fold  # noqa: PLC0415

        collected = Fold.collect(containers, cls.from_value(()))
        return collected.map(_starapply(function))  # type: ignore


@final
class Invalid(Validated[Any, _ErrorType_co]):
    """
    Represents a calculation which has failed.

    Stores accumulated errors as an immutable tuple.
    """

    __slots__ = ()

    _inner_value: tuple[_ErrorType_co, ...]

    def __init__(self, inner_value: tuple[_ErrorType_co, ...]) -> None:
        """Invalid constructor; ``inner_value`` must be a tuple of errors."""
        super().__init__(inner_value)

    if not TYPE_CHECKING:  # noqa: WPS604  # pragma: no branch

        def alt(self, function):
            """Applies ``function`` to each individual error in the tuple."""
            return Invalid(
                tuple(function(error) for error in self._inner_value),
            )

        def map(self, function):
            """Does nothing for ``Invalid``."""
            return self

        def bind(self, function):
            """Does nothing for ``Invalid``."""
            return self

        #: Alias for `bind` method. Part of the `ValidatedBasedN` interface.
        bind_validated = bind

        def lash(self, function):
            """Composes this container with a function returning container."""
            return function(self._inner_value)

        def apply(self, container):
            """Accumulates errors when ``container`` is also ``Invalid``."""
            if isinstance(container, Invalid):
                return Invalid(self._inner_value + container.failure())
            return self

        def value_or(self, default_value):
            """Returns default value for failed container."""
            return default_value

    def swap(self):
        """Invalids swap to :class:`Valid` containing the error tuple."""
        return Valid(self._inner_value)

    def unwrap(self) -> Never:
        """Raises an exception, since it does not have a value inside."""
        raise UnwrapFailedError(self)

    def failure(self) -> tuple[_ErrorType_co, ...]:
        """Returns failed error tuple."""
        return self._inner_value


@final
class Valid(Validated[_ValueType_co, Any]):
    """
    Represents a calculation which has succeeded and contains the result.

    Contains the computation value.
    """

    __slots__ = ()

    _inner_value: _ValueType_co

    def __init__(self, inner_value: _ValueType_co) -> None:
        """Valid constructor."""
        super().__init__(inner_value)

    if not TYPE_CHECKING:  # noqa: WPS604  # pragma: no branch

        def alt(self, function):
            """Does nothing for ``Valid``."""
            return self

        def map(self, function):
            """Composes current container with a pure function."""
            return Valid(function(self._inner_value))

        def bind(self, function):
            """Binds current container to a function that returns container."""
            return function(self._inner_value)

        #: Alias for `bind` method. Part of the `ValidatedBasedN` interface.
        bind_validated = bind

        def lash(self, function):
            """Does nothing for ``Valid``."""
            return self

        def apply(self, container):
            """Calls a wrapped function in a container on this container."""
            if isinstance(container, Valid):
                return self.map(container.unwrap())
            return container

        def value_or(self, default_value):
            """Returns the value for successful container."""
            return self._inner_value

    def swap(self):
        """Valids swap to :class:`Invalid` wrapping the value in a 1-tuple."""
        return Invalid((self._inner_value,))

    def unwrap(self) -> _ValueType_co:
        """Returns the unwrapped value from successful container."""
        return self._inner_value

    def failure(self) -> Never:
        """Raises an exception for successful container."""
        raise UnwrapFailedError(self)


# Aliases:

#: Alias for ``Validated[_ValueType_co, Exception]``.
ValidatedE: TypeAlias = Validated[_ValueType_co, Exception]


# Decorators:

_ExceptionType = TypeVar('_ExceptionType', bound=Exception)


@overload
def validated(
    function: Callable[_FuncParams, _ValueType_co],
    /,
) -> Callable[_FuncParams, ValidatedE[_ValueType_co]]: ...


@overload
def validated(
    exceptions: tuple[type[_ExceptionType], ...],
) -> Callable[
    [Callable[_FuncParams, _ValueType_co]],
    Callable[_FuncParams, Validated[_ValueType_co, _ExceptionType]],
]: ...


def validated(  # noqa: WPS234
    exceptions: (
        Callable[_FuncParams, _ValueType_co] | tuple[type[_ExceptionType], ...]
    ),
) -> (
    Callable[_FuncParams, ValidatedE[_ValueType_co]]
    | Callable[
        [Callable[_FuncParams, _ValueType_co]],
        Callable[_FuncParams, Validated[_ValueType_co, _ExceptionType]],
    ]
):
    """
    Decorator to convert exception-throwing function to ``Validated`` container.

    Should be used with care, since it only catches ``Exception`` subclasses.
    It does not catch ``BaseException`` subclasses.

    .. code:: python

      >>> from returns.validated import Invalid, Valid, validated

      >>> @validated
      ... def might_raise(arg: int) -> float:
      ...     return 1 / arg

      >>> assert might_raise(1) == Valid(1.0)
      >>> assert isinstance(might_raise(0), Invalid)
      >>> assert might_raise.__name__ == 'might_raise'

    You can also use it with explicit exception types as the first argument:

    .. code:: python

      >>> from returns.validated import Invalid, Valid, validated

      >>> @validated(exceptions=(ZeroDivisionError,))
      ... def might_raise(arg: int) -> float:
      ...     return 1 / arg

      >>> assert might_raise(1) == Valid(1.0)
      >>> assert isinstance(might_raise(0), Invalid)

    In this case, only exceptions that are explicitly
    listed are going to be caught.
    """

    def factory(
        inner_function: Callable[_FuncParams, _ValueType_co],
        inner_exceptions: tuple[type[_ExceptionType], ...],
    ) -> Callable[_FuncParams, Validated[_ValueType_co, _ExceptionType]]:
        @wraps(inner_function)
        def decorator(
            *args: _FuncParams.args,
            **kwargs: _FuncParams.kwargs,
        ) -> Validated[_ValueType_co, _ExceptionType]:
            try:
                return Valid(inner_function(*args, **kwargs))
            except inner_exceptions as exc:
                return Invalid((exc,))

        return decorator

    if isinstance(exceptions, tuple):
        return lambda function: factory(function, exceptions)
    return factory(
        exceptions,
        (Exception,),  # type: ignore[arg-type]
    )
