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

"""Gating rules: conditions under which a child argument is active.

A rule is evaluated against a child hyperparameter and returns 'True' (always
active), 'False' (never active), or a ConfigSpace condition. The first two come
from folding statically known parents: pinned values and signature defaults.
"""


from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from numbers import Real
from typing import Any, Callable

from ConfigSpace.conditions import (
    AndConjunction,
    Condition,
    Conjunction,
    EqualsCondition,
    GreaterThanCondition,
    InCondition,
    LessThanCondition,
    NotEqualsCondition,
    OrConjunction,
)
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    IntegerHyperparameter,
    NumericalHyperparameter,
    OrdinalHyperparameter,
)

from ._binding import unbox


class Rule(ABC):
    """Base class for gating rules.

    Rules reference the legal values of parents to determine whether a child is
    active. Subclasses implement:

    - 'is_active(child, lookup)': 'lookup(name)' returns the hyperparameter to
      evaluate for a parent (searched, pinned, or a constant holding the
      target's default). Return 'True' or 'False' when the outcome is static,
      otherwise a ConfigSpace condition or conjunction.
    - 'parents()': the names of every parent the rule reads.
    - 'leaves()': leaf rules yield themselves; combinators yield the leaves of
      their children. A combinator that forgets this hides its leaves from
      checks made by 'Spec.compile()'.

    Rules combine with '&' ('AllOf') and '|' ('AnyOf').
    """

    @abstractmethod
    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        """Evaluate the rule for a child hyperparameter.

        Return 'True' or 'False' if the outcome is already decided, otherwise a
        ConfigSpace condition on 'child'. 'lookup' maps a parent name to the
        hyperparameter to evaluate.
        """

    @abstractmethod
    def parents(self) -> set[str]:
        """Return the names of every parent this rule reads."""

    @abstractmethod
    def leaves(self) -> Iterator["Rule"]:
        """Yield the leaf rules.

        A leaf yields itself, a combinator its children's leaves.
        """

    def __and__(self, other: "Rule") -> "AllOf":
        """Return a rule that is true when both this rule and 'other' are true."""
        return AllOf((self, other))

    def __or__(self, other: "Rule") -> "AnyOf":
        """Return a rule that is true when this rule or 'other' is true."""
        return AnyOf((self, other))


@dataclass(frozen=True)
class LeafRule(Rule, ABC):
    """Base class for leaf gating rules.

    Rules reference the legal values of parents to determine whether a child is
    active. Subclasses implement:

    - 'test(value)': when given a choice from a categorical-like parent, return
      whether that choice satisfies this rule.
    - 'on_numerical(child, parent)': logic used when the parent is a numerical
      hyperparameter. Return 'True' or 'False' when the outcome is static,
      otherwise a ConfigSpace condition or conjunction. May forgo definition to
      forgo supporting numerical parents.
    """

    parent: str

    @abstractmethod
    def test(self, value: Any, /) -> bool:
        """Test whether a value satisfies the rule."""

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | Condition | Conjunction:
        """Handle a searched 'Integer' or 'Float' parent; unsupported by default."""
        _ = child
        raise TypeError(f"{type(self).__name__!r} needs a categorical-like parent; "
            f"received {type(parent).__name__!r}")

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        """Return 'True', 'False', or a 'Condition' or 'Conjunction' on the parent.

        For categorical-like ('CategoricalHyperparameter', 'OrdinalHyperparameter',
        or 'Constant') parents, the condition is always 'InCondition'.
        """
        parent_hparam = lookup(self.parent)
        if isinstance(parent_hparam, NumericalHyperparameter):
            return self.on_numerical(child, parent_hparam)
        choices = _choices(parent_hparam)
        satisfying = [choice for choice in choices if self.test(unbox(choice))]
        if len(satisfying) == 0:
            return False
        if len(satisfying) == len(choices):
            return True
        return InCondition(child, parent_hparam, satisfying)

    def parents(self) -> set[str]:
        """Return the name of the single parent."""
        return {self.parent}

    def leaves(self) -> Iterator[Rule]:
        """Yield this rule; it has no children."""
        yield self


@dataclass(frozen=True)
class In(LeafRule):
    """True if the parent's value is in the given set.

    Values are compared unboxed. If every (or no) possible parent value is in
    the set, the rule folds to 'True' (or 'False'); otherwise it becomes an
    'InCondition'.
    """

    values: Iterable

    def __post_init__(self):
        """Cast 'values' to 'frozenset'."""
        object.__setattr__(self, "values", frozenset(self.values))

    def test(self, value: Any, /) -> bool:
        """Return whether the value exists in the 'values' set."""
        return value in self.values

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | InCondition:
        """Return 'True', 'False', or an 'OrConjunction' on the parent."""
        num_values = set(value for value in self.values if isinstance(value, Real))
        if len(num_values) == 0:
            return False
        min_value = min(num_values)
        max_value = max(num_values)
        if parent.lower > max_value or parent.upper < min_value:
            return False
        if isinstance(parent, IntegerHyperparameter) and len(set(
            range(parent.lower, parent.upper + 1)
        ) - num_values) == 0:
            return True
        satisfying = [
            value
            for value in num_values
            if parent.lower <= value <= parent.upper
        ]
        return InCondition(child, parent, satisfying)


@dataclass(frozen=True)
class Is(LeafRule):
    """True if the parent's value equals the given value.

    Folds to 'True' or 'False' when the outcome is decided; otherwise it
    becomes an 'EqualsCondition'.
    """

    value: Any

    def test(self, value: Any, /) -> bool:
        """Return whether the value equals 'value'."""
        return value == self.value

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | EqualsCondition:
        """Return 'True', 'False', or a 'EqualsCondition' on the parent."""
        if not isinstance(self.value, Real):
            return False
        if parent.lower == parent.upper == self.value:
            return True
        if parent.lower > self.value or parent.upper < self.value:
            return False
        return EqualsCondition(child, parent, self.value)


@dataclass(frozen=True)
class Not(LeafRule):
    """True if the parent's value differs from the given value.

    Folds to 'True' or 'False' when the outcome is decided; otherwise it
    becomes a 'NotEqualsCondition'.

    Caution: if the parent is itself conditionally active, this rule is true
    whenever the parent is inactive and its signature default differs from the
    given value. ConfigSpace evaluates every condition on an inactive parent as
    false, so it cannot express that, and 'Spec.compile()' raises. Prefer 'In'
    or 'Is' for such parents.
    """

    value: Any

    def test(self, value: Any, /) -> bool:
        """Return whether the value does not equal 'value'."""
        return value != self.value

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | NotEqualsCondition:
        """Return 'True', 'False', or a 'NotEqualsCondition' on the parent."""
        if not isinstance(self.value, Real):
            return True
        if parent.lower > self.value or parent.upper < self.value:
            return True
        if parent.lower == parent.upper == self.value:
            return False
        return NotEqualsCondition(child, parent, self.value)


@dataclass(frozen=True)
class IsInstance(LeafRule):
    """True if the parent's value is an instance of the given type(s).

    Folds to 'True' or 'False' when the outcome is decided; otherwise
    it becomes an 'InCondition' over the matching values.
    Note that 'bool' is a subclass of 'int'.
    """

    kind: type | tuple[type, ...]

    def test(self, value: Any, /) -> bool:
        """Return whether the value is an instance of 'kind' (or a subclass)."""
        return isinstance(value, self.kind)

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool:
        """Return 'True' or 'False'."""
        _ = child
        return isinstance(parent.lower, self.kind)


@dataclass(frozen=True)
class Gt(LeafRule):
    """True if the parent's value is greater than the given threshold.

    Folds to 'True' or 'False' when the outcome is decided; otherwise
    it becomes a 'GreaterThanCondition' or an `InCondition' over the
    matching values.
    """

    threshold: float

    def test(self, value: Any, /) -> bool:
        """Return whether the value is greater than 'threshold'."""
        return value > self.threshold

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | GreaterThanCondition:
        """Return 'True', 'False', or a 'GreaterThanCondition' on the parent."""
        if parent.lower > self.threshold:
            return True
        if parent.upper <= self.threshold:
            return False
        return GreaterThanCondition(child, parent, self.threshold)


@dataclass(frozen=True)
class Lt(LeafRule):
    """True if the parent's value is less than the given threshold.

    Folds to 'True' or 'False' when the outcome is decided; otherwise
    it becomes a 'LessThanCondition' or an `InCondition' over the
    matching values.
    """

    threshold: float

    def test(self, value: Any, /) -> bool:
        """Return whether the value is less than 'threshold'."""
        return value < self.threshold

    def on_numerical(
        self,
        child: Hyperparameter,
        parent: NumericalHyperparameter,
    ) -> bool | LessThanCondition:
        """Return 'True', 'False', or a 'LessThanCondition' on the parent."""
        if parent.upper < self.threshold:
            return True
        if parent.lower >= self.threshold:
            return False
        return LessThanCondition(child, parent, self.threshold)


@dataclass(frozen=True)
class AllOf(Rule):
    """True if every given rule is true.

    Static results are folded: any 'False' makes the result 'False', and rules
    that are always true are dropped. The remaining conditions are joined with
    an 'AndConjunction'.
    """

    rules: tuple[Rule, ...]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        """Combine the child rules with logical AND."""
        conditions: list[Condition | Conjunction] = []
        for rule in self.rules:
            is_active = rule.is_active(child, lookup)
            if is_active is False:
                return is_active
            if is_active is not True:
                conditions.append(is_active)
        if len(conditions) == 0:
            return True
        return conditions[0] if len(conditions) == 1 else AndConjunction(*conditions)

    def parents(self) -> set[str]:
        """Return the union of the child rules' parents."""
        return set(parent for rule in self.rules for parent in rule.parents())

    def leaves(self) -> Iterator[Rule]:
        """Yield the leaves of every child rule."""
        for rule in self.rules:
            yield from rule.leaves()


@dataclass(frozen=True)
class AnyOf(Rule):
    """True if at least one given rule is true.

    Static results are folded: any 'True' makes the result 'True', and rules
    that are never true are dropped. The remaining conditions are joined with
    an 'OrConjunction'.
    """

    rules: tuple[Rule, ...]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        """Combine the child rules with logical OR."""
        conditions: list[Condition | Conjunction] = []
        for rule in self.rules:
            is_active = rule.is_active(child, lookup)
            if is_active is True:
                return is_active
            if is_active is not False:
                conditions.append(is_active)
        if len(conditions) == 0:
            return False
        return conditions[0] if len(conditions) == 1 else OrConjunction(*conditions)

    def parents(self) -> set[str]:
        """Return the union of the child rules' parents."""
        return set(parent for rule in self.rules for parent in rule.parents())

    def leaves(self) -> Iterator[Rule]:
        """Yield the leaves of every child rule."""
        for rule in self.rules:
            yield from rule.leaves()


def _choices(hparam: Hyperparameter) -> list[Any]:
    """Return the values a categorical-like hyperparameter can take, as stored."""
    if isinstance(hparam, CategoricalHyperparameter):
        return list(hparam.choices)
    if isinstance(hparam, OrdinalHyperparameter):
        return list(hparam.sequence)
    if isinstance(hparam, Constant):
        return [hparam.value]
    raise TypeError("'parent' must be a categorical hyperparameter or constant, "
        f"got {type(hparam).__name__!r}")


# def _choices_match(
#     hparam: Hyperparameter,
#     to_match: Iterable,
# ) -> bool | list[Any]:
#     """Compare a parent's choices to a set of unboxed values.
#
#     Returns 'True' if every choice matches, 'False' if none does, and otherwise
#     the matching choices (still boxed) in the parent's order.
#     """
#     choices = _choices(hparam)
#     live_activating = [choice for choice in choices if unbox(choice) in to_match]
#     if len(live_activating) == 0:
#         return False
#     if len(live_activating) == len(choices):
#         return True
#     return live_activating
