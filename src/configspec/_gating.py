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

"""Gating: dropping arguments that can never be active and conditioning the rest.

A `Gate` attaches a `Rule` to a spec field. `gate()` evaluates the rules of all
fields against what actually ended up in the space and returns the
hyperparameters and conditions to add to a `ConfigurationSpace`.
"""


from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
import inspect
from types import MappingProxyType
from typing import Any

from ConfigSpace.conditions import (
    Condition,
    Conjunction,
)
from ConfigSpace.hyperparameters import (
    Constant,
    Hyperparameter,
)

from ._binding import Binding, box
from ._fields import Default
from ._vocab import DEFAULT
from .rules import Rule


_ParamMap = MappingProxyType[str, inspect.Parameter]


@dataclass(frozen=True)
class Gate:
    """Makes a spec field's activity depend on a rule.

    `rule` decides when the field is active. `inactive_value` is passed to the
    target when the rule is statically false (e.g., a pinned parent that never
    satisfies it); ``DEFAULT`` omits the argument. When the rule becomes a
    ConfigSpace condition, the argument is simply absent while inactive, so a
    non-default `inactive_value` is rejected there.
    """

    rule: Rule
    inactive_value: Any | Default = DEFAULT


@dataclass
class _Gated:
    """Accumulates the fields that survive gating and what rules can see of them.

    `simple` maps field names to their single hyperparameter, `composed` holds
    names of multi-part fields (which cannot be parents), and `conditionals`
    holds fields that ended up with conditions.
    """

    hparams: list[Hyperparameter] = field(default_factory=list)
    conditions: list[Condition | Conjunction] = field(default_factory=list)
    simple: dict[str, Hyperparameter] = field(default_factory=dict)
    composed: set[str] = field(default_factory=set)
    conditionals: set[str] = field(default_factory=set)

    def keep(self, name: str, hparams: Sequence[Hyperparameter]) -> None:
        """Record a surviving field, and make it visible to later rules."""
        self.hparams += hparams
        if len(hparams) == 1:
            self.simple[name] = hparams[0]
        else:
            self.composed.add(name)

    def lookup(self, name: str, parameters: _ParamMap) -> Hyperparameter:
        """Return the hyperparameter a rule should evaluate for ``name``.

        Fields that are absent or were gated off fall back to the target's
        signature default, which is what the target will actually use.
        Raises `TypeError` for composed fields.
        """
        if (hparam := self.simple.get(name)) is not None:
            return hparam
        if name in self.composed:
            raise TypeError(f"{name!r} is a composed argument "
                "and cannot be used for gating")
        return _default_const(name, parameters)


def _gating_order(gates: Mapping[str, Gate], names: Iterable[str]) -> list[str]:
    """Order field names so that every gate's parents come before it.

    Raises `graphlib.CycleError` if the gates are cyclic.
    """
    graph = {
        name: gates[name].rule.parents() if name in gates else set()
        for name in names
    }
    return [name for name in TopologicalSorter(graph).static_order() if name in graph]


def _default_const(
    name: str,
    parameters: _ParamMap,
) -> Constant:
    """Return a constant holding the target's default for ``name``.

    Raises `ValueError` if the target has no such parameter or the parameter
    has no default.
    """
    if name not in parameters:
        raise ValueError(f"{name!r} is not a parameter in the target signature; "
            "If it is a kwarg, a value must be provided")
    default = parameters[name].default
    if default is inspect.Parameter.empty:
        raise ValueError(f"A value must be provided for {name!r}")
    return Constant(name, box(default))


def _check_conditional_parents(
    name: str,
    rule: Rule,
    child_hparam: Hyperparameter,
    conditionals: set[str],
    parameters: _ParamMap,
) -> None:
    """Reject rules that ConfigSpace would evaluate differently from the target.

    ConfigSpace treats a condition on an inactive parent as false, but the
    target then uses the parent's signature default, which may satisfy the
    rule. For each leaf that reads a conditionally active parent, evaluate it
    against the parent's default and raise `ValueError` if that is true.
    """
    # `AllOf` with a statically false parent and at least one conditional parent
    # raises, even though it would be okay to accept. Extra logic can be implemented
    # to handle this case, if proves relevant.
    for leaf in rule.leaves():
        risky = leaf.parents() & conditionals
        if not risky:
            continue
        if leaf.is_active(
            child_hparam,
            lambda n: _default_const(n, parameters),
        ) is True:
            raise ValueError(f"{name!r} is conditioned on conditional field(s) "
                f"{sorted(risky)}, whose defaults satisfy the rule when they are "
                "inactive, which ConfigSpace cannot express. Restructuring gates "
                "may help: e.g., replacing `Not` rules with `In` or `Is`")


def _gate_field(
    name: str,
    binding: Binding,
    gate: Gate,
    gated: _Gated,
    parameters: _ParamMap,
) -> None:
    """Evaluate one gated field's rule and record the outcome in ``gated``.

    A field with several hyperparameters (a composed field) is dropped if any
    part's rule is false, so a partial argument is never produced.
    """
    _check_conditional_parents(
        name,
        gate.rule,
        binding.hparams[0],
        gated.conditionals,
        parameters,
    )
    outcomes = [
        gate.rule.is_active(hparam, lambda n: gated.lookup(n, parameters))
        for hparam in binding.hparams
    ]
    if any(outcome is False for outcome in outcomes):
        if gate.inactive_value is not DEFAULT:
            gated.keep(name, (Constant(name, box(gate.inactive_value)),))
        return
    conditions = [outcome for outcome in outcomes if not isinstance(outcome, bool)]
    if len(conditions) != 0:
        if gate.inactive_value is not DEFAULT:
            raise ValueError(f"{name!r} has a non-default inactive value "
                "and is conditionally active, which ConfigSpace cannot express")
        gated.conditions += conditions
        gated.conditionals.add(name)
    gated.keep(name, binding.hparams)


def gate(
    gates: Mapping[str, Gate],
    bindings: Mapping[str, Binding],
    parameters: _ParamMap,
) -> tuple[list[Hyperparameter], list[Condition | Conjunction]]:
    """Drop fields whose rules can never be true and attach conditions to the rest.

    ``gates`` maps field names to gates, ``bindings`` maps every spec field to its
    binding, and ``parameters`` is the target's signature. Fields are visited
    parents-first, so each rule sees which of its parents survived and whether
    they are themselves conditional. Parents that are absent or were dropped
    are evaluated at their signature defaults.

    Returns the hyperparameters to add to the space, then the conditions
    (add them in that order). Raises `KeyError` for a gate on a name that is
    not a spec field, `ValueError` for rules ConfigSpace cannot express
    faithfully or parents without a usable default, and `TypeError` for
    composed or non-categorical parents.
    """
    if unknown := gates.keys() - bindings.keys():
        raise KeyError("Gates are defined for names absent from spec fields: "
            f"{sorted(unknown)}")
    gated = _Gated()
    for name in _gating_order(gates, bindings):
        binding = bindings[name]
        if len(binding.hparams) == 0:
            continue
        if name in gates:
            _gate_field(name, binding, gates[name], gated, parameters)
        else:
            gated.keep(name, binding.hparams)
    return gated.hparams, gated.conditions
