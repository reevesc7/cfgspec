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

"""Reusable `combine()` callables for `Composed` fields.

A composer receives one keyword argument per part tag and returns the value of
the composed target argument. Composers are frozen dataclasses (no lambdas) so
they pickle and have readable reprs. Fields of a dataclass composer may be
`Derived`; they are resolved against context arguments at bind time.
"""


from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class AsRange:
    """Builds an ordered ``(lo, hi)`` pair from a start and a width.

    Searching ``lo`` and ``width`` independently guarantees ``lo <= hi``, which two
    independently searched enpoints cannot. ``hi`` is ``lo + width``, clamped to
    the optional ``hi_bound``. `kind` is the sequence type returned.
    """

    kind: type = tuple

    def __call__(
        self,
        lo: float,
        width: float,
        hi_bound: float | None = None,
    ) -> Sequence[float | int]:
        """Return ``kind((lo, min(lo + width, hi_bound)))``."""
        if hi_bound is None:
            hi_bound = float("inf")
        return self.kind((lo, min(lo + width, hi_bound)))


@dataclass(frozen=True)
class AsSequence:
    """Builds a sequence from parts tagged by index (see `sequence_tag()`).

    This is the composer `as_field()` uses for tuples and lists containing
    fields. `kind` is the sequence type returned.
    """

    kind: type

    def __call__(self, **parts: Any) -> Sequence[Any]:
        """Return `kind` of the parts, ordered by index."""
        return self.kind(parts[sequence_tag(index)] for index in range(len(parts)))


@dataclass(frozen=True)
class SearchedOrValue:
    """Switches between a searched value and a fixed fallback.

    Takes parts ``searched`` and ``active``. Returns ``searched`` when
    ``active`` is truthy and the fixed `value` otherwise, so a boolean
    hyperparameter can toggle whether another hyperparameter is used.
    """

    value: Any

    def __call__(self, searched: Any, active: bool) -> Any:
        """Return `searched` if ``active`` else the fixed value."""
        return searched if active else self.value


def as_dict(**kwargs: Any) -> dict[str, Any]:
    """Return any kwargs as a `dict` with `str` keys."""
    return dict(kwargs)


def sequence_tag(index: int) -> str:
    """Given an index, return the tag of a component in a sequence-like `Composed`.

    Just converts the index to `str`.
    """
    return str(index)
