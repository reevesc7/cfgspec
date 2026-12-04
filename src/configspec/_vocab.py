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


from typing import Any

from ConfigSpace import Categorical, Float, Integer

from .fields import Default, Derived, Searched


DEFAULT = Default()


def searched_b(**kwargs: Any) -> Searched:
    """Sugar for a True/False 'Searched(ConfigSpace.Categorical)' field."""
    return Searched(Categorical, items=(True, False), **kwargs)


def searched_c(*items: Any | Derived, **kwargs: Any) -> Searched:
    """Sugar for a 'Searched(ConfigSpace.Categorical)' field."""
    return Searched(Categorical, items=items, **kwargs)


def searched_f(lo: float | Derived, hi: float | Derived, **kwargs: Any) -> Searched:
    """Sugar for a 'Searched(ConfigSpace.Float)' field."""
    return Searched(Float, bounds=(lo, hi), **kwargs)


def searched_i(lo: int | Derived, hi: int | Derived, **kwargs: Any) -> Searched:
    """Sugar for a 'Searched(ConfigSpace.Integer)' field."""
    return Searched(Integer, bounds=(lo, hi), **kwargs)
