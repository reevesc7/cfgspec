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

"""Machinery for specifications and compilations thereof."""

from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import inspect
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Self

from ConfigSpace import ConfigurationSpace
import numpy as np

from ._typing import ToRng
from .fields import as_field
from .gating import Gate, gate
from .parser import KwargParser


@dataclass(frozen=True)
class CompiledSpec:
    """Result of 'Spec.compile()'.

    Bundles the target callable, a 'ConfigurationSpace', and a 'KwargParser'.
    """

    target: Callable
    space: ConfigurationSpace
    parser: KwargParser

    def seed(self, seed: ToRng = None) -> None:
        seed = np.random.default_rng(seed)
        self.space.seed(int(seed.integers(2 ** 32)))

    def sample(self) -> dict[str, Any]:
        return self.parser(self.space.sample_configuration())


@dataclass(frozen=True, kw_only=True)
class Spec(ABC):
    """Abstract class for specifications.

    Inherit from this class to define a spec.
    Add fields to the definition to define target arguments.
    Set the value if the 'gates' class variable to define gates (i.e., conditions).
    """

    gates: ClassVar[Mapping[str, Gate]] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        """Return a new instance of this spec with altered values."""
        return replace(self, **changes)

    def compile(
        self,
        target: Callable,
        **context: Any,
    ) -> CompiledSpec:
        """Compile this spec against a given target callable and context.

        The target's signature default is used to determine whether rules with
        missing or gated-off parents evaluate to true or false. As such, the
        target must be compatible with 'inspecs.signature()'.
        """
        bindings = {
            field.name: as_field(getattr(self, field.name)).bind(field.name, **context)
            for field in fields(self)
        }
        parameters = inspect.signature(target).parameters
        _validate_args(set(bindings.keys()), parameters)
        hparams, conditions = gate(self.gates, bindings, parameters)
        space = ConfigurationSpace()
        space.add(*hparams, *conditions)
        parser = KwargParser(tuple(
            arg
            for binding in bindings.values()
            for arg in binding.composed_args
        ))
        return CompiledSpec(target, space, parser)


def _validate_args(
    keywords: set[str],
    parameters: Mapping[str, inspect.Parameter],
) -> None:
    if any(param.kind is param.VAR_KEYWORD for param in parameters.values()):
        return
    accepted_args = {
        name for name, param in parameters.items()
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    }
    if len(extras := keywords - accepted_args) != 0:
        raise ValueError(f"Spec fields do not match target signature: {extras}")
