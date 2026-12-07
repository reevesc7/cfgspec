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

"""Conversion of sampled configurations into target keyword arguments."""


from dataclasses import dataclass
from typing import Any, Mapping

from ._binding import ComposedArg, unbox


@dataclass(frozen=True)
class KwargParser:
    """Converts a sampled `Configuration` into target keyword arguments.

    Unwraps the boxed values of constant and categorical hyperparameters, then
    combines the parts of each composed argument into a single argument,
    removing the part keys. Recipes are applied in order, so nested
    compositions are combined before the compositions that contain them.

    A composed argument whose parts are all absent (because it was gated off)
    is omitted. A composed argument with only some parts present is an error.
    The input mapping is not modified.
    """

    composed_args: tuple[ComposedArg, ...] = ()

    def __call__(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """Return the target keyword arguments for one sampled configuration.

        Raises `ValueError` if only some parts of a composed argument are present.
        """
        parsed = {key: unbox(value) for key, value in kwargs.items()}
        for composed in self.composed_args:
            active_keys = [key for key in composed.keys().values() if key in parsed]
            if len(active_keys) == 0:
                continue
            if len(active_keys) != len(composed.tags):
                raise ValueError(f"Key mismatch for {composed.name!r}: {active_keys}")
            parts = {tag: parsed.pop(key) for tag, key in composed.keys().items()}
            parsed[composed.name] = composed.combine(**parts)
        return parsed
