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


from importlib.metadata import PackageNotFoundError, version

from ._typing import ToRng
from ._vocab import (
    DEFAULT,
    searched_b,
    searched_c,
    searched_f,
    searched_i,
)
from .binding import Field
from .fields import Composed, Derived, Searched
from .gating import Gate
from .parser import KwargParser
from .rules import (
    AllOf,
    AnyOf,
    In,
    Is,
    IsInstance,
    Not,
    Rule,
)
from .spec import CompiledSpec, Spec


__all__ = [
    "ToRng",
    "DEFAULT",
    "searched_b",
    "searched_c",
    "searched_f",
    "searched_i",
    "Field",
    "Composed",
    "Derived",
    "Searched",
    "Gate",
    "KwargParser",
    "AllOf",
    "AnyOf",
    "In",
    "Is",
    "IsInstance",
    "Not",
    "Rule",
    "CompiledSpec",
    "Spec",
]


try:
    __version__ = version("configspec")
except PackageNotFoundError as e:
    __version__ = "0.0.0"
