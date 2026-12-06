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

"""Gating rules: conditions under which a child argument is active.

A rule is evaluated against a child hyperparameter and returns 'True' (always
active), 'False' (never active), or a ConfigSpace condition. The first two come
from folding statically known parents: pinned values and signature defaults.
"""


from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Callable

from ConfigSpace.conditions import (
    AndConjunction,
    Condition,
    Conjunction,
    EqualsCondition,
    InCondition,
    NotEqualsCondition,
    OrConjunction,
)
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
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
      otherwise a ConfigSpace condition on 'child'.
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


@dataclass(frozen=True)
class In(Rule):
    """True if the parent's value is in the given set.

    The parent must be categorical-like ('CategoricalHyperparameter',
    'OrdinalHyperparameter', or 'Constant'), otherwise 'TypeError' is raised.
    Values are compared unboxed. If every (or no) possible parent value is in
    the set, the rule folds to 'True' (or 'False'); otherwise it becomes an
    'InCondition' listing the matching values in the parent's order.
    """

    parent: str
    values: frozenset

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | InCondition:
        """Return 'True', 'False', or an 'InCondition' on the parent."""
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, self.values)
        if isinstance(parent_matches, bool):
            return parent_matches
        return InCondition(child, parent_hparam, parent_matches)

    def parents(self) -> set[str]:
        """Return the name of the single parent."""
        return {self.parent}

    def leaves(self) -> Iterator[Rule]:
        """Yield this rule; it has no children."""
        yield self


@dataclass(frozen=True)
class Is(Rule):
    """True if the parent's value equals the given value.

    The parent must be categorical-like ('CategoricalHyperparameter',
    'OrdinalHyperparameter', or 'Constant'). Folds to 'True' or 'False' when
    the outcome is decided; otherwise it becomes an 'EqualsCondition'.
    """

    parent: str
    value: Any

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | EqualsCondition:
        """Return 'True', 'False', or an 'EqualsCondition' on the parent."""
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, {self.value})
        if isinstance(parent_matches, bool):
            return parent_matches
        return EqualsCondition(child, parent_hparam, parent_matches[0])

    def parents(self) -> set[str]:
        """Return the name of the single parent."""
        return {self.parent}

    def leaves(self) -> Iterator[Rule]:
        """Yield this rule; it has no children."""
        yield self


@dataclass(frozen=True)
class IsInstance(Rule):
    """True if the parent's value is an instance of the given type(s).

    The parent must be categorical-like ('CategoricalHyperparameter',
    'OrdinalHyperparameter', or 'Constant'). Folds to 'True' or 'False' when
    the outcome is decided; otherwise it becomes an 'InCondition' over the
    matching values. Note that 'bool' is a subclass of 'int'.
    """

    parent: str
    kind: type | tuple[type, ...]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | InCondition:
        """Return 'True', 'False', or an 'InCondition' over the matching values."""
        parent_hparam = lookup(self.parent)
        parent_choices = _choices(parent_hparam)
        parent_matches = [
            choice
            for choice in parent_choices
            if isinstance(unbox(choice), self.kind)
        ]
        if len(parent_matches) == 0:
            return False
        if len(parent_matches) == len(parent_choices):
            return True
        return InCondition(child, parent_hparam, parent_matches)

    def parents(self) -> set[str]:
        """Return the name of the single parent."""
        return {self.parent}

    def leaves(self) -> Iterator[Rule]:
        """Yield this rule; it has no children."""
        yield self


@dataclass(frozen=True)
class Not(Rule):
    """True if the parent's value differs from the given value.

    The parent must be categorical-like ('CategoricalHyperparameter',
    'OrdinalHyperparameter', or 'Constant'). Folds to 'True' or 'False' when
    the outcome is decided; otherwise it becomes a 'NotEqualsCondition'.

    Caution: if the parent is itself conditionally active, this rule is true
    whenever the parent is inactive and its signature default differs from the
    given value. ConfigSpace evaluates every condition on an inactive parent as
    false, so it cannot express that, and 'Spec.compile()' raises. Prefer 'In'
    or 'Is' for such parents.
    """

    parent: str
    value: Any

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | NotEqualsCondition:
        """Return 'True', 'False', or a 'NotEqualsCondition' on the parent."""
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, {self.value})
        if isinstance(parent_matches, bool):
            return not parent_matches
        return NotEqualsCondition(child, parent_hparam, parent_matches[0])

    def parents(self) -> set[str]:
        """Return the name of the single parent."""
        return {self.parent}

    def leaves(self) -> Iterator[Rule]:
        """Yield this rule; it has no children."""
        yield self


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


def _choices_match(
    hparam: Hyperparameter,
    to_match: Iterable,
) -> bool | list[Any]:
    """Compare a parent's choices to a set of unboxed values.

    Returns 'True' if every choice matches, 'False' if none does, and otherwise
    the matching choices (still boxed) in the parent's order.
    """
    choices = _choices(hparam)
    live_activating = [choice for choice in choices if unbox(choice) in to_match]
    if len(live_activating) == 0:
        return False
    if len(live_activating) == len(choices):
        return True
    return live_activating
