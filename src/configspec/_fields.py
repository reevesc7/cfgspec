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

"""Field kinds: the objects a spec field may hold.

Every field implements ``bind(name, **context) -> Binding``. A spec field may
also hold a plain value (pinned with `Const`), or a tuple/list containing
fields (converted to a `Composed`); see `as_field()`.
"""


from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Callable

from ConfigSpace import Categorical
from ConfigSpace.hyperparameters import Constant, Hyperparameter

from ._binding import Binding, ComposedArg, Field, encode_tag, box
from .composers import AsSequence, sequence_tag


@dataclass(frozen=True)
class Composed(Field):
    """A target argument assembled from several parts.

    Each part may be any field or plain value (including `Derived` and nested
    `Composed`), but not ``DEFAULT``. Parts are bound as separate hyperparameters
    named by ``encode_tag(name, tag)``. When a configuration is parsed,
    ``combine(**parts)`` is called with one keyword per tag to produce the
    argument. Use this for tuple-valued arguments, ordered ranges (see
    `AsRange`), or objects built from several searched values.

    If `combine` is a dataclass instance, its fields are resolved against the
    context arguments at bind time, so a composer may depend on the context
    (e.g., a `Derived` feature count). Plain functions are used unchanged.

    A composed argument is gated as a unit (all parts or none) and cannot be
    the parent of a rule.
    """

    parts: Mapping[str, Any]
    combine: Callable[..., Any]

    def bind(self, name: str, /, **context: Any) -> Binding:
        """Bind every part under its tagged name and record the combine recipe.

        Raises `ValueError` if a part binds to nothing (e.g., ``DEFAULT``).
        """
        hparams: list[Hyperparameter] = []
        composed_args: list[ComposedArg] = []
        tags: list[str] = []
        for tag, part in self.parts.items():
            tagged_name = encode_tag(name, tag)
            part_binding = as_field(part).bind(tagged_name, **context)
            if len(part_binding.hparams) == 0:
                raise ValueError(f"{name!r} part {tag!r} must be non-default")
            hparams += part_binding.hparams
            composed_args += part_binding.composed_args
            tags.append(tag)
        composed_args.append(ComposedArg(
            name,
            tuple(tags),
            _resolve_composer(self.combine, **context),
        ))
        return Binding(tuple(hparams), tuple(composed_args))


@dataclass(frozen=True)
class Const(Field):
    """A fixed value passed to the target.

    Any value is allowed, including ``None``, which is passed explicitly (use
    ``DEFAULT`` to omit an argument instead). Bound as a `ConfigSpace.Constant`.
    """

    value: Any

    def bind(self, name: str, /, **_context: Any) -> Binding:
        """Bind to a `Constant` holding the boxed value."""
        return Binding((Constant(name, box(self.value)),))


class Default(Field):
    """Marker for an omitted argument: the target uses its own default.

    Binds to nothing. Use the ``DEFAULT`` instance instead of creating new ones.
    """

    def bind(self, _name: str, /, **_context: Any) -> Binding:
        """Bind to nothing, so the argument is omitted."""
        return Binding()


@dataclass(frozen=True)
class Derived(Field):
    """A value computed from the context when the spec is compiled.

    `func` receives the context mapping and may return a plain value, ``DEFAULT``,
    or any field (including another `Derived`), which is then bound normally.
    `Derived` may also appear inside `Searched` keyword arguments (e.g., a
    bound), `Composed` parts, and dataclass composer fields. There it must
    resolve to a plain value, or to a field where a field is allowed.

    Use named module-level functions instead of lambdas if specs will be pickled.
    """

    func: Callable

    def __call__(self, /, **context) -> Any:
        """Return the raw result of ``func(context)`` without binding it."""
        return self.func(**context)

    def bind(self, name: str, /, **context: Any) -> Binding:
        """Compute the value from the context, and bind the result as a field."""
        return as_field(self.func(**context)).bind(name, **context)


@dataclass(frozen=True, slots=True)
class Searched(Field):
    """A hyperparameter searched over by ConfigSpace.

    `factory` is a ConfigSpace hyperparameter constructor (e.g., `Float`,
    `Integer`, `Categorical`) and the keyword arguments are forwarded to it.
    The hyperparameter's name is assigned when the field binds, so passing
    ``name`` is an error. `Derived` values in the keyword arguments are resolved
    against the context first. Categorical items and defaults are boxed so
    arbitrary values survive (see `ValueWrapper`). The ``searched_*()`` helpers
    are shorthand for the common cases.
    """

    factory: Callable[..., Hyperparameter]
    kwargs: dict[str, Any]

    def __init__(
        self,
        factory: Callable[..., Hyperparameter],
        /,
        **kwargs: Any,
    ) -> None:
        """Store the hyperparameter factory and a copy of its keyword arguments.

        Raises `TypeError` if ``name`` is passed.
        """
        if "name" in kwargs:
            raise TypeError("'name' is assigned by the builder")
        object.__setattr__(self, "factory", factory)
        object.__setattr__(self, "kwargs", dict(kwargs))

    def bind(self, name: str, /, **context: Any) -> Binding:
        """Resolve the keyword arguments and build the named hyperparameter."""
        kwargs = _resolve(self.kwargs, **context)
        if self.factory is Categorical:
            kwargs["items"] = tuple(box(item) for item in kwargs["items"])
            default = kwargs.get("default")
            if default is not None:
                kwargs["default"] = box(default)
        return Binding((self.factory(name, **kwargs),))


def as_field(value: Any) -> Field:
    """Convert any value to a `Field`.

    Returns `Field` as-is. Tuples and lists with at least one `Field` element
    are converted to a `Composed`. Everything else is converted to `Const`.
    """
    if isinstance(value, Field):
        return value
    if isinstance(value, (tuple, list)) and any(isinstance(el, Field) for el in value):
        return Composed({
            sequence_tag(index): el
            for index, el in enumerate(value)
        }, AsSequence(type(value)))
    return Const(value)


def _resolve_composer(composer: Callable, /, **context: Any) -> Any:
    """Return the composer with any `Derived` dataclass fields resolved.

    Functions, `partial` objects, and classes are returned unchanged.
    """
    if not is_dataclass(composer) or isinstance(composer, type):
        return composer
    replacements = {
        field.name: _resolve(getattr(composer, field.name), **context)
        for field in fields(composer)
    }
    return replace(composer, **replacements)


def _rebuild(original: Any, items: Iterable[Any]) -> Any:
    """Recreate a tuple or list (including named tuples) with new items."""
    items = list(items)
    if isinstance(original, tuple) and hasattr(original, "_fields"):
        return type(original)(*items)
    return type(original)(items)


def _resolve(value: Any, /, **context: Any) -> Any:
    """Resolve `Derived` and `Const` wrappers in a plain value.

    Recurses through tuples, lists, and dict values (not keys). Fields that
    cannot be a plain value (`Searched`, `Composed`, `Default`) raise `TypeError`.
    """
    if isinstance(value, Derived):
        return _resolve(value(**context), **context)
    if isinstance(value, Const):
        return value.value
    if isinstance(value, Field):
        raise TypeError("Cannot resolve value of field "
            f"{value!r}, type {type(value).__name__!r}")
    if isinstance(value, (tuple, list)):
        return _rebuild(value, (_resolve(v, **context) for v in value))
    if isinstance(value, dict):
        return {key: _resolve(v, **context) for key, v in value.items()}
    return value
