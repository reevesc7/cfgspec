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
from typing import Any, Mapping

from .binding import ComposedArg, unwrap


@dataclass(frozen=True)
class KwargParser:
    """Parses outputted 'Configuration' to target callable arguments.

    Unwraps wrapped values from constant and categorical hyperparameters.
    Composes composed field components into single arguments.
    """

    composed_args: tuple[ComposedArg, ...] = ()

    def __call__(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        parsed = {key: unwrap(value) for key, value in kwargs.items()}
        for composed in self.composed_args:
            active_keys = [key for key in composed.keys().values() if key in parsed]
            if len(active_keys) == 0:
                continue
            if len(active_keys) != len(composed.tags):
                raise ValueError(f"Key mismatch for {composed.name!r}: {active_keys}")
            parts = {tag: parsed.pop(key) for tag, key in composed.keys().items()}
            parsed[composed.name] = composed.combine(**parts)
        return parsed
