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

"""Sugar for the most common fields."""


from typing import Any, SupportsFloat, SupportsIndex

from ConfigSpace import Categorical, Float, Integer

from ._fields import Default, Derived, Searched


DEFAULT = Default()
"""Field value meaning "do not pass this argument; defer to target's default"."""


def searched_b(**kwargs: Any) -> Searched:
    """Sugar for a ``Searched(ConfigSpace.Categorical)`` field over True and False.

    Keyword arguments are forwarded to `ConfigSpace.Categorical`.
    """
    return Searched(Categorical, items=(True, False), **kwargs)


def searched_c(*items: Any | Derived, **kwargs: Any) -> Searched:
    """Sugar for a ``Searched(ConfigSpace.Categorical)`` field.

    Items may be any values, including ``None`` and tuples, or `Derived` values
    resolved against the context at bind time. Keyword arguments (e.g.,
    ``default``, ``weights``) are forwarded to `ConfigSpace.Categorical`.
    """
    return Searched(Categorical, items=items, **kwargs)


def searched_f(
    lo: SupportsFloat | Derived,
    hi: SupportsFloat | Derived,
    **kwargs: Any,
) -> Searched:
    """Sugar for a ``Searched(ConfigSpace.Float)`` field over [lo, hi].

    Bounds may be `Derived` values. Keyword arguments (e.g., ``log``, ``default``)
    are forwarded to `ConfigSpace.Float`.
    """
    return Searched(Float, bounds=(lo, hi), **kwargs)


def searched_i(
    lo: SupportsIndex | Derived,
    hi: SupportsIndex | Derived,
    **kwargs: Any,
) -> Searched:
    """Sugar for a ``Searched(ConfigSpace.Integer)`` field over [lo, hi].

    Bounds may be `Derived` values. Keyword arguments (e.g., ``log``, ``default``)
    are forwarded to `ConfigSpace.Integer`.
    """
    return Searched(Integer, bounds=(lo, hi), **kwargs)
