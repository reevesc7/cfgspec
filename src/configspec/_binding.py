# configspec - Specification logic for working with ConfigSpace
# Copyright (C) 2026  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this program.
# If not, see <https://www.gnu.org/licenses/>.

"""Data types shared by fields, gating, and the parser."""


from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

from ConfigSpace.hyperparameters import Hyperparameter


@dataclass(frozen=True)
class ValueBox:
    """Opaque box for the value of a constant or categorical hyperparameter.

    Arbitrary values (``None``, tuple, bools, callables, ...) can be rejected,
    coerced, or conflated by ConfigSpace (e.g., ``True`` and ``1`` compare equal).
    Boxing them keeps the original value intact. Fields box values when they
    bind, `KwargParser` unboxes sampled values, and rules compare against
    unboxed values (see `unbox()`).
    """

    value: Any


@dataclass(frozen=True)
class ComposedArg:
    """Recipe for assembling one target argument from several hyperparameters.

    ``name`` is the target argument, ``tags`` are the ordered tags of its parts,
    and ``combine`` is called with one keyword per tag. Each part lives in the
    space under the name given by `encode_tag()`.
    """

    name: str
    tags: tuple[str, ...]
    combine: Callable[..., Any]

    def keys(self) -> dict[str, str]:
        """Retrieve a mapping of tags to full hyperparameter names."""
        return {tag: encode_tag(self.name, tag) for tag in self.tags}


@dataclass(frozen=True)
class Binding:
    """Everything a field contributes to a compiled spec.

    `hparams` are the hyperparameters to add to the space. An empty tuple means
    the argument is omitted and the target uses its own default.
    `composed_args` are the recipes the parser needs to rebuild composed
    arguments. Inner (nested) recipes are ordered before the recipes that use them.
    """

    hparams: tuple[Hyperparameter, ...] = ()
    composed_args: tuple[ComposedArg, ...] = ()


@runtime_checkable
class Field(Protocol):
    """Protocol for objects that can bind themselves to an argument name.

    `bind()` receives the argument name (or a tagged name, for a part of a
    `Composed`) and the search-space context, and returns a `Binding`.
    Any object with a compatible `bind()` method counts as a `Field`.
    """

    def bind(self, name: str, /, **context: Any) -> Binding:
        """Bind this field to an argument name."""


def box(value: Any) -> ValueBox:
    """Box a value so ConfigSpace treats it as opaque."""
    return ValueBox(value)


def unbox(value: Any) -> Any:
    """Return the value inside a `ValueBox`; anything else is returned as-is."""
    return value.value if isinstance(value, ValueBox) else value


def encode_tag(name: str, tag: str) -> str:
    """Return the hyperparameter name of one part of a composed argument.

    For example, ``encode_tag("kernel", "lo")`` is ``"kernel_@lo"``. The ``"@"``
    keeps part names from colliding with real target argument names.
    """
    return f"{name}_@{tag}"
