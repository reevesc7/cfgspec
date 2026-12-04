# configspec - Specification logic for working with ConfigSpace
# Copyright (C) 2026  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

from ConfigSpace.hyperparameters import Hyperparameter


@dataclass(frozen=True)
class ValueWrapper:
    """Wrapper used do keep values of constant and categorical hyperparameters safe."""

    value: Any


@dataclass(frozen=True)
class ComposedArg:
    name: str
    tags: tuple[str, ...]
    combine: Callable[..., Any]

    def keys(self) -> dict[str, str]:
        """Retrieve a mapping of tags to full hyperparameter names."""
        return {tag: encode_tag(self.name, tag) for tag in self.tags}


@dataclass(frozen=True)
class Binding:
    hparams: tuple[Hyperparameter, ...] = ()
    composed_args: tuple[ComposedArg, ...] = ()


@runtime_checkable
class Field(Protocol):
    def bind(self, name: str, /, **context: Any) -> Binding: ...


def wrap(value: Any) -> ValueWrapper:
    return ValueWrapper(value)


def unwrap(value: Any) -> Any:
    return value.value if isinstance(value, ValueWrapper) else value


def encode_tag(name: str, tag: str) -> str:
    return f"{name}_@{tag}"
