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

"""configspec: declarative specifications for ConfigSpace.

A 'Spec' is a frozen dataclass whose fields mirror the keyword arguments of a
target callable (e.g., an estimator class). Fields dictate what to do with each
argument: leave it to the target ('DEFAULT'), pin a value, search over it
('Searched, 'searched_*'), build it from several parts ('Composed'), or compute it
from context variables ('Derived').
'Gate's define conditional dependencies between fields.

Compiling a spec against a target and context yields a 'CompiledSpec': a bundled
'ConfigurationSpace' and 'KwargParser' that turns sampled configurations into
keyword arguments for the target.

    spec = MyRidgeSpec(alpha=searched_f(1e-3, 1e3, log=True))
    compiled = spec.compile(Ridge, **context)
    compiled.seed(0)
    model = Ridge(**compiled.sample())
"""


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
except PackageNotFoundError:
    __version__ = "0.0.0"
