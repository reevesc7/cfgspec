import pickle

from ConfigSpace import Float
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    FloatHyperparameter,
    IntegerHyperparameter,
)
import pytest

from configspec import (
    DEFAULT,
    Composed,
    Derived,
    Searched,
    searched_b,
    searched_c,
    searched_f,
    searched_i,
)
from configspec.binding import unwrap
from configspec.composers import AsSequence
from configspec.fields import Const, as_field


class TestAsField:
    def test_plain_value_becomes_const(self):
        assert isinstance(as_field(3), Const)

    def test_field_passes_through(self):
        field = searched_i(1, 5)
        assert as_field(field) is field

    def test_sequence_without_field_is_a_constant(self):
        assert isinstance(as_field((1, 2)), Const)

    @pytest.mark.parametrize("kind", [tuple, list])
    def test_sequence_with_a_field_becomes_composed(self, kind):
        field = as_field(kind([searched_i(1, 5), 3]))
        assert isinstance(field, Composed)
        assert field.combine == AsSequence(kind)


class TestConst:
    @pytest.mark.parametrize("value", [None, 0, "x", (1, 2), [1, 2], True])
    def test_builds_a_constant_that_unwraps_to_the_value(self, value, context):
        binding = Const(value).bind("p", **context)
        (hparam,) = binding.hparams
        assert isinstance(hparam, Constant)
        assert unwrap(hparam.value) == value

    def test_non_is_a_real_value_not_default(self, context):
        assert len(Const(None).bind("p", **context).hparams) == 1


class TestDefault:
    def test_binds_to_nothing(self, context):
        binding = DEFAULT.bind("p", **context)
        assert binding.hparams == () and binding.composed_args == ()


class TestSearched:
    def test_name_kwarg_is_rejected(self):
        with pytest.raises(TypeError):
            Searched(Float, name="x")

    def test_integer_bounds_and_name(self, context):
        (hparam,) = searched_i(1, 9).bind("k", **context).hparams
        assert hparam.name == "k"
        assert isinstance(hparam, IntegerHyperparameter)
        assert(hparam.lower, hparam.upper) == (1, 9)

    def test_derived_bounds_are_resolved(self, context):
        field = searched_i(1, Derived(lambda **c: c["n_features"]))
        (hparam,) = field.bind("k", **context).hparams
        assert isinstance(hparam, IntegerHyperparameter)
        assert hparam.upper == context["n_features"]

    def test_log_float(self, context):
        (hparam,) = searched_f(1.0e-3, 1.0e3, log=True).bind("a", **context).hparams
        assert isinstance(hparam, FloatHyperparameter)
        assert hparam.log is True

    def test_categorical_items_are_wrapped_and_roundtrip(self, context):
        field = searched_c("a", "b", default="b")
        (hparam,) = field.bind("c", **context).hparams
        assert unwrap(hparam.default_value) == "b"

    def test_searched_b_offers_both_booleans(self, context):
        (hparam,) = searched_b().bind("b", **context).hparams
        assert isinstance(hparam, CategoricalHyperparameter)
        assert {unwrap(choice) for choice in hparam.choices} == {True, False}

    def test_bind_does_not_mutate_the_field(self, context):
        field = searched_c("a", "b", default="a")
        before = dict(field.kwargs)
        field.bind("c", **context)
        assert field.kwargs == before


class TestDerived:
    def test_returning_a_plain_value_binds_a_constant(self, context):
        (hparam,) = Derived(lambda **c: c["n_features"]).bind("n", **context).hparams
        assert isinstance(hparam, Constant)
        assert unwrap(hparam.value) == context["n_features"]

    def test_may_return_a_field(self, context):
        derived = Derived(lambda **c: searched_i(1, c["n_samples"]))
        (hparam,) = derived.bind("k", **context).hparams
        assert isinstance(hparam, IntegerHyperparameter)
        assert hparam.upper == context["n_samples"]

    def text_may_return_default(self, context):
        derived = Derived(lambda **c: DEFAULT)
        assert derived.bind("k", **context).hparams == ()


class TestComposed:
    def test_parts_get_tagged_names(self, context):
        field = Composed(
            {"lo": searched_f(0.0, 1.0), "hi": searched_f(1.0, 2.0)},
            lambda lo, hi: (lo, hi),
        )
        binding = field.bind("rng", **context)
        assert [hparam.name for hparam in binding.hparams] == ["rng_@lo", "rng_@hi"]
        (arg,) = binding.composed_args
        assert arg.name == "rng" and arg.tags == ("lo", "hi")

    def test_default_part_is_rejected(self, context):
        field = Composed({"a": DEFAULT}, lambda a: a)
        with pytest.raises(ValueError):
            field.bind("rng", **context)

    def test_nested_composed_emits_inner_args_first(self, context):
        inner = Composed({"x": searched_i(1, 2)}, lambda x: x)
        outer = Composed({"in": inner, "y": searched_i(1, 2)}, lambda **p: p)
        binding = outer.bind("o", **context)
        assert [arg.name for arg in binding.composed_args] == ["o_@in", "o"]

    def test_context_dependent_composer_is_resolved_at_bind(self, context):
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class NeedsFeatures:
            n: object
            def __call__(self, a):
                return (a, self.n)
        field = Composed(
            {"a": searched_i(1, 2)},
            NeedsFeatures(Derived(lambda **c: c["n_features"])),
        )
        (arg,) = field.bind("p", **context).composed_args
        assert isinstance(arg.combine, NeedsFeatures)
        assert arg.combine.n == context["n_features"]

    def test_resolved_composer_pickles(self, context):
        field = Composed({"a": searched_i(1, 2)}, AsSequence(tuple))
        (arg,) = field.bind("p", **context).composed_args
        assert pickle.loads(pickle.dumps(arg)) == arg
