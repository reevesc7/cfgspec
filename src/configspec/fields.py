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


from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from ConfigSpace import Categorical
from ConfigSpace.hyperparameters import Constant, Hyperparameter

from .binding import Binding, ComposedArg, Field, encode_tag, wrap
from .composers import AsSequence, sequence_tag


@dataclass(frozen=True)
class Composed(Field):
    parts: Mapping[str, Any]
    combine: Callable[..., Any]

    def bind(self, name: str, context: Mapping[str, Any] = {}) -> Binding:
        hparams: list[Hyperparameter] = []
        composed_args: list[ComposedArg] = []
        tags: list[str] = []
        for tag, part in self.parts.items():
            tagged_name = encode_tag(name, tag)
            part_binding = as_field(part).bind(tagged_name, context)
            if len(part_binding.hparams) == 0:
                raise ValueError(f"{name!r} part {tag!r} must be non-default")
            hparams += part_binding.hparams
            composed_args += part_binding.composed_args
            tags.append(tag)
        composed_args.append(ComposedArg(
            name,
            tuple(tags),
            _resolve_composer(self.combine, context),
        ))
        return Binding(tuple(hparams), tuple(composed_args))


@dataclass(frozen=True)
class Const(Field):
    value: Any

    def bind(self, name: str, _context: Mapping[str, Any] = {}) -> Binding:
        return Binding((Constant(name, wrap(self.value)),))


class Default(Field):
    def bind(self, _name: str, _context: Mapping[str, Any] = {}) -> Binding:
        return Binding()


@dataclass(frozen=True)
class Derived(Field):
    func: Callable[[Mapping[str, Any]], Any]

    def __call__(self, context) -> Any:
        return self.func(context)

    def bind(self, name: str, context: Mapping[str, Any] = {}) -> Binding:
        return as_field(self.func(context)).bind(name, context)


@dataclass(frozen=True, slots=True)
class Searched(Field):
    factory: Callable[..., Hyperparameter]
    kwargs: dict[str, Any]

    def __init__(self, factory: Callable[..., Hyperparameter], **kwargs: Any) -> None:
        if "name" in kwargs:
            raise TypeError("'name' is assigned by the builder")
        object.__setattr__(self, "factory", factory)
        object.__setattr__(self, "kwargs", dict(kwargs))

    def bind(self, name: str, context: Mapping[str, Any] = {}) -> Binding:
        kwargs = _resolve(self.kwargs, context)
        if self.factory is Categorical:
            kwargs["items"] = tuple(wrap(item) for item in kwargs["items"])
            default = kwargs.get("default")
            if default is not None:
                kwargs["default"] = wrap(default)
        return Binding((self.factory(name, **kwargs),))


def as_field(value: Any) -> Field:
    """Convert any value to a 'Field'.

    Returns 'Field' as-is.
    Tuples and lists with at least one 'Field' element are converted to a 'Composed'.
    Everything else is converted to 'Const'.
    """
    if isinstance(value, Field):
        return value
    if isinstance(value, (tuple, list)) and any(isinstance(el, Field) for el in value):
        return Composed({
            sequence_tag(index): el
            for index, el in enumerate(value)
        }, AsSequence(type(value)))
    return Const(value)


def _resolve_composer(composer: Callable, context: Mapping[str, Any]) -> Any:
    if not is_dataclass(composer) or isinstance(composer, type):
        return composer
    replacements = {
        field.name: _resolve(getattr(composer, field.name), context)
        for field in fields(composer)
    }
    return replace(composer, **replacements)


def _rebuild(original: Any, items: Iterable[Any]) -> Any:
    items = list(items)
    if isinstance(original, tuple) and hasattr(original, "_fields"):
        return type(original)(*items)
    return type(original)(items)


def _resolve(value: Any, context: Mapping[str, Any]) -> Any:
    if isinstance(value, Derived):
        return _resolve(value(context), context)
    if isinstance(value, Const):
        return value.value
    if isinstance(value, Field):
        raise TypeError("Cannot resolve value of field "
            f"{value!r}, type {type(value).__name__!r}")
    if isinstance(value, (tuple, list)):
        return _rebuild(value, (_resolve(v, context) for v in value))
    if isinstance(value, dict):
        return {key: _resolve(v, context) for key, v in value.items()}
    return value
