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
from typing import Any, Sequence


@dataclass(frozen=True)
class AsRange:
    kind: type = tuple

    def __call__(
        self,
        lo: float | int,
        width: float | int,
        hi_bound: float | int | None = None,
    ) -> Sequence[float | int]:
        if hi_bound is None:
            hi_bound = float("inf")
        return self.kind((lo, min(lo + width, hi_bound)))


@dataclass(frozen=True)
class AsSequence:
    kind: type

    def __call__(self, **parts: Any) -> Sequence[Any]:
        return self.kind(parts[sequence_tag(index)] for index in range(len(parts)))


@dataclass(frozen=True)
class SearchedOrValue:
    value: Any

    def __call__(self, searched: Any, active: bool) -> Any:
        return searched if active else self.value


def as_dict(**kwargs: Any) -> dict[str, Any]:
    """Return any kwargs as a 'dict' with 'str' keys."""
    return dict(kwargs)


def sequence_tag(index: int) -> str:
    """Given an index, return the tag of a component in a sequence-like 'Composed'.

    Just converts the index to 'str'.
    """
    return str(index)
