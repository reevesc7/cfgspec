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

"""Machinery for specifications and compilations thereof."""


from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import inspect
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Self

from ConfigSpace import ConfigurationSpace

from ._fields import as_field
from ._gating import Gate, gate
from ._parser import KwargParser


@dataclass(frozen=True)
class CompiledSpec:
    """Result of `Spec.compile()`.

    Bundles the target callable, a `ConfigurationSpace`, and a `KwargParser`.
    The space and parser are meant to be used together: configurations sampled
    from the space must be passed through the parser to get target arguments.
    """

    target: Callable
    space: ConfigurationSpace
    parser: KwargParser
    fields: frozenset[str]

    def seed(self, seed: int) -> None:
        """Seed the configuration space.

        The seed determines the sequence of results from `sample()` and
        `space.sample_configuration()`. Each call reseeds the bound space.
        """
        self.space.seed(seed)

    def sample(self) -> dict[str, Any]:
        """Sample one set of keyword arguments for the target.

        A configuration is sampled from the bound space and passed through the
        bound parser. If calling `sample_configuration()` on the space directly,
        pass the result through the parser before using it.

        Usage: ``compiled.target(**compiled.sample())``.
        """
        return self.parser(self.space.sample_configuration())

    @property
    def omitted_fields(self) -> frozenset[str]:
        """Fields statically left as `target` signature default."""
        return self.fields - self.space.keys()


@dataclass(frozen=True, kw_only=True)
class Spec(ABC):
    """Abstract class for specifications.

    Inherit from this class (as a frozen, keyword-only dataclass) to define a
    spec. Each dataclass field names a keyword argument of the target. A field
    holds one of:

    - ``DEFAULT``: omit the argument and let the target decide.
    - A plain value: pass the argument as a fixed value (``None`` included).
    - A `Searched` field (or ``searched_*()`` helper): search over the argument.
    - A `Composed` field, or a tuple/list containing fields: build the argument
      from several searched or fixed parts.
    - A `Derived` field: compute any of the above from the context arguments.

    Set the `gates` class variable to make arguments conditional on others.
    Specs are plain data: create variants with `replace()` and turn a spec
    into a search space with `compile()`.

    Example:
        @dataclass(frozen=True, kw_only=True)
        class RidgeSpec(Spec):
            gates = {"max_iter": Gate(In("solver", frozenset({"sag", "saga"})))}
            alpha: Field | float = DEFAULT
            solver: Field | str = DEFAULT
            max_iter: Field | int = DEFAULT

        spec = RidgeSpec(
            alpha=searched_f(1e-3, 1e3, log=True),
            solver=searched_c("auto", "sag"),
        )
        compiled = spec.compile(Ridge, context)
        compiled.seed(0)
        model = Ridge(**compiled.sample())

    """

    gates: ClassVar[Mapping[str, Gate]] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        """Return a new instance of this spec with altered values."""
        return replace(self, **changes)

    def compile(
        self,
        target: Callable,
        /,
        **context: Any,
    ) -> CompiledSpec:
        """Compile this spec against a target callable and context arguments.

        "Context" keyword arguments supply the values that `Derived` fields
        read (e.g., the number of samples or features); the same spec can be
        compiled against different contexts. Every field is bound, gating drops
        or conditions arguments, and the result is a `CompiledSpec` holding the
        space and the parser.

        The target's signature defaults decide how rules evaluate for parents
        that are missing or gated off, so the target must work with
        `inspect.signature()`. Raises `ValueError` if a spec field is not an
        argument of the target (unless it accepts ``**kwargs``), plus the errors
        documented on `gate()`.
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
        return CompiledSpec(target, space, parser, frozenset(
            field.name for field in fields(self)
        ))


def _validate_args(
    keywords: set[str],
    parameters: Mapping[str, inspect.Parameter],
) -> None:
    """Raise `ValueError` if spec fields name arguments the target cannot take.

    Targets that accept ``**kwargs`` accept any name. Positional-only parameters
    cannot be passed by keyword, so they count as unaccepted.
    """
    if any(param.kind is param.VAR_KEYWORD for param in parameters.values()):
        return
    accepted_args = {
        name for name, param in parameters.items()
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    }
    if len(extras := keywords - accepted_args) != 0:
        raise ValueError(f"Spec fields do not match target signature: {extras}")
