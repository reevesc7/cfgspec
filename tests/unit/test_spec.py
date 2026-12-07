"""End-to-end tests: 'Spec.compile(target, context) -> CompiledSpec -> sample.

Toy specs use toy analogs of sklearn classed and declare only a few fields,
so the tests exercise the engine without depending on the production spec catalog.
"""
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, dataclass, fields
import pickle
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import pytest
from ConfigSpace import ConfigurationSpace

from configspec import (
    DEFAULT,
    CompiledSpec,
    Composed,
    Derived,
    Gate,
    KwargParser,
    Spec,
    searched_c,
    searched_f,
    searched_i,
)
from configspec.rules import In, Is


@dataclass
class ToyKernelRidge:
    alpha: float | Sequence[float] = 1.0
    kernel: str = "linear"
    gamma: float | None = None
    degree: float = 3.0
    coef0: float = 1.0


@dataclass
class ToyRidge:
    alpha: float | Sequence[float] = 1.0
    fit_intercept: bool = True
    solver: str = "auto"
    random_state: int | None = None


@dataclass(frozen=True, kw_only=True)
class ToyKernelRidgeSpec(Spec):
    gates: ClassVar = MappingProxyType({
        "gamma": Gate(In("kernel", frozenset({"rbf", "poly"}))),
        "degree": Gate(Is("kernel", "poly")),
        "coef0": Gate(In("kernel", frozenset({"poly", "sigmoid"}))),
    })

    alpha: Any = DEFAULT
    kernel: Any = DEFAULT
    gamma: Any = DEFAULT
    degree: Any = DEFAULT
    coef0: Any = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ToyRidgeSpec(Spec):
    alpha: Any = DEFAULT
    fit_intercept: Any = DEFAULT
    solver: Any = DEFAULT
    random_state: Any = Derived(lambda **c: c["random_state"])


def sample_kwargs(
    space: ConfigurationSpace,
    parser: KwargParser,
    n: int = 25,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sample n configurations and return the parsed constructor kwargs."""
    space.seed(seed)
    return [parser(dict(space.sample_configuration())) for _ in range(n)]


def names(compiled: CompiledSpec) -> list[str]:
    return sorted(compiled.space.keys())


@pytest.fixture
def full_kernel_ridge() -> ToyKernelRidgeSpec:
    return ToyKernelRidgeSpec(
        alpha=searched_f(1.0e-3, 1.0e2, log=True),
        kernel=searched_c("rbf", "poly", "linear", "sigmoid"),
        gamma=searched_f(1.0e-3, 1.0, log=True),
        degree=searched_i(2, 4),
        coef0=searched_f(-1.0, 1.0),
    )


@pytest.fixture
def compiled_kridge(context, full_kernel_ridge: Spec) -> CompiledSpec:
    return full_kernel_ridge.compile(ToyKernelRidge, **context)


class TestCompile:
    def test_returns_compiled_spec(self, context):
        compiled = ToyRidgeSpec().compile(ToyRidge, **context)
        assert isinstance(compiled, CompiledSpec)
        assert compiled.target is ToyRidge
        assert isinstance(compiled.space, ConfigurationSpace)
        assert isinstance(compiled.parser, KwargParser)

    def test_all_default_spec_is_empty(self, context):
        compiled = ToyKernelRidgeSpec().compile(ToyKernelRidge, **context)
        compiled.seed(seed=0)
        assert names(compiled) == []
        assert compiled.sample() == {}

    def test_pinned_values_appear_in_every_sample(self, context):
        spec = ToyRidgeSpec(fit_intercept=False, solver="svd")
        compiled = spec.compile(ToyRidge, **context)
        for kwargs in sample_kwargs(compiled.space, compiled.parser, n=3):
            assert kwargs["fit_intercept"] is False and kwargs["solver"] == "svd"

    def test_none_is_not_omitted(self, context):
        compiled = ToyRidgeSpec(random_state=None).compile(ToyRidge, **context)
        compiled.seed(seed=0)
        assert compiled.sample() == {"random_state": None}

    def test_default_marker_omits_argument(self, context):
        compiled = ToyRidgeSpec(random_state=DEFAULT).compile(ToyRidge, **context)
        compiled.seed(seed=0)
        assert compiled.sample() == {}

    def test_context_values_flow_through(self, context):
        compiled = ToyRidgeSpec().compile(ToyRidge, **{**context, "random_state": 123})
        compiled.seed(seed=0)
        assert compiled.sample() == {"random_state": 123}

    def test_context_may_be_any_mapping(self):
        context = MappingProxyType({"random_state": 5})
        compiled = ToyRidgeSpec().compile(ToyRidge, **context)
        compiled.seed(seed=0)
        assert compiled.sample() == {"random_state": 5}

    def test_derived_bounds_respect_context(self, context):
        spec = ToyRidgeSpec(
            alpha=searched_f(1.0e-3, Derived(lambda **c: c["n_samples"])),
        )
        compiled = spec.compile(ToyRidge, **context)
        for kwargs in sample_kwargs(compiled.space, compiled.parser):
            assert 1.0e-3 <= kwargs["alpha"] <= context["n_samples"]

    def test_recompiling_gives_equal_spaces(self, context, full_kernel_ridge: Spec):
        a = full_kernel_ridge.compile(ToyKernelRidge, **context)
        b = full_kernel_ridge.compile(ToyKernelRidge, **context)
        assert a.space == b.space and a.parser == b.parser

    def test_spec_compiles_against_different_contexts(self, context):
        spec = ToyRidgeSpec(
            alpha=searched_f(1.0, Derived(lambda **c: float(c["n_samples"]))),
        )
        small = spec.compile(ToyRidge, **{**context, "n_samples": 10})
        large = spec.compile(ToyRidge, **{**context, "n_samples": 1000})
        assert small.space["alpha"].upper == 10 # type: ignore
        assert large.space["alpha"].upper == 1000 # type: ignore

    def test_compile_does_not_mutate_spec(self, context, full_kernel_ridge: Spec):
        before = full_kernel_ridge
        snapshot = {field.name: getattr(before, field.name) for field in fields(before)}
        full_kernel_ridge.compile(ToyKernelRidge, **context)
        assert snapshot == {
            field.name: getattr(before, field.name)
            for field in fields(before)
        }

    def test_replace_returns_new_spec(self):
        spec = ToyRidgeSpec(solver="svd")
        other = spec.replace(solver="cholesky")
        assert spec.solver == "svd" and other.solver == "cholesky"

    def test_spec_is_frozen(self):
        with pytest.raises(FrozenInstanceError):
            ToyRidgeSpec().alpha = 1 # type: ignore

    def test_spec_compiles_against_different_targets(self, context):
        # Only the signature matters; a different target with
        # identical signature yields the same space
        def other(alpha=1.0, fit_intercept=True, solver="auto", random_state=None):
            _ = alpha, fit_intercept, solver, random_state
        spec = ToyRidgeSpec(solver=searched_c("a", "b"))
        assert spec.compile(
            ToyRidge,
            **context,
        ).space == spec.compile(other, **context).space


class TestCompiledSpecSample:
    def test_same_seed_gives_same_sample(self, compiled_kridge: CompiledSpec):
        compiled_kridge.seed(seed=3)
        first = compiled_kridge.sample()
        compiled_kridge.seed(seed=3)
        assert first == compiled_kridge.sample()

    def test_different_seeds_differ(self, compiled_kridge: CompiledSpec):
        results = set()
        for seed in range(20):
            compiled_kridge.seed(seed=seed)
            results.add(repr(compiled_kridge.sample()))
        assert len(results) > 1

    def test_resampling_differs(self, compiled_kridge: CompiledSpec):
        compiled_kridge.seed(seed=0)
        assert len({repr(compiled_kridge.sample()) for _ in range(10)}) > 1

    def test_generator_seed_raises(self, compiled_kridge: CompiledSpec):
        with pytest.raises(TypeError):
            compiled_kridge.seed(seed=np.random.default_rng(1)) # type: ignore

    def test_unseeded_sampling_works(self, compiled_kridge: CompiledSpec):
        assert isinstance(compiled_kridge.sample(), dict)

    def test_samples_are_unwrapped_values(self, context):
        compiled = ToyRidgeSpec(
            solver=searched_c("svd", "cholesky"),
            fit_intercept=searched_c(True, False),
        ).compile(ToyRidge, **context)
        sample = compiled.sample()
        assert isinstance(sample["solver"], str)
        assert isinstance(sample["fit_intercept"], bool)

    def test_sample_is_fresh_dict_each_call(self, context):
        compiled = ToyRidgeSpec(solver="svd").compile(ToyRidge, **context)
        compiled.seed(seed=0)
        first = compiled.sample()
        first["solver"] = "changed"
        compiled.seed(seed=0)
        assert compiled.sample()["solver"] == "svd"

    def test_samples_construct_target(self, compiled_kridge: CompiledSpec):
        for seed in range(20):
            compiled_kridge.seed(seed=seed)
            compiled_kridge.target(**compiled_kridge.sample())

    def test_compiled_spec_is_frozen(self, context):
        compiled = ToyRidgeSpec().compile(ToyRidge, **context)
        with pytest.raises(FrozenInstanceError):
            compiled.target = ToyKernelRidge # type: ignore


class TestGatedSampling:
    def test_children_survive_searched_parent(self, compiled_kridge: CompiledSpec):
        assert names(compiled_kridge) == ["alpha", "coef0", "degree", "gamma", "kernel"]
        assert {
            condition.child.name
            for condition in compiled_kridge.space.conditions
        } == {"gamma", "degree", "coef0"}

    def test_only_relevant_kwargs_emitted(self, compiled_kridge: CompiledSpec):
        allowed = {
            "rbf": {"alpha", "kernel", "gamma"},
            "poly": {"alpha", "kernel", "gamma", "degree", "coef0"},
            "linear": {"alpha", "kernel"},
            "sigmoid": {"alpha", "kernel", "coef0"},
        }
        seen = set()
        for kwargs in sample_kwargs(
            compiled_kridge.space,
            compiled_kridge.parser,
            n=80,
        ):
            assert set(kwargs) == allowed[kwargs["kernel"]]
            seen.add(kwargs["kernel"])
        assert seen == set(allowed)

    def test_omitted_fields(self):
        compiled = ToyKernelRidgeSpec(
            kernel="rbf",
            gamma=0.1,
            coef0=1.0,
        ).compile(ToyKernelRidge)
        assert len(compiled.omitted_fields ^ {"alpha", "degree", "coef0"}) == 0

    def test_pinned_parent_collapses_conditions(self):
        spec = ToyKernelRidgeSpec(
            kernel="poly",
            gamma=searched_f(1.0e-3, 1.0),
            degree=searched_i(2, 4),
        )
        compiled = spec.compile(ToyKernelRidge)
        assert compiled.space.conditions == []
        for kwargs in sample_kwargs(compiled.space, compiled.parser, n=5):
            assert kwargs["kernel"] == "poly"
            assert "degree" in kwargs

    def test_pinned_irrelevant_child_dropped(self):
        spec = ToyKernelRidgeSpec(kernel="linear", degree=3)
        compiled = spec.compile(ToyKernelRidge)
        compiled.seed(seed=0)
        assert compiled.sample() == {"kernel": "linear"}

    def test_unset_parent_uses_sig_default(self):
        # 'kernel' default is "linear"
        spec = ToyKernelRidgeSpec(gamma=searched_f(1.0e-3, 1.0), degree=3)
        assert names(spec.compile(ToyKernelRidge)) == []

    def test_target_default_changes_outcome(self, context):
        def rbf_default(alpha=1.0, kernel="rbf", gamma=None, degree=3.0, coef0=1.0):
            _ = alpha, kernel, gamma, degree, coef0
        spec = ToyKernelRidgeSpec(gamma=searched_f(1.0e-3, 1.0))
        assert names(spec.compile(rbf_default, **context)) == ["gamma"]

    def test_gate_parent_without_target_default_raises(self):
        def no_default(kernel, alpha=1.0, gamma=None, degree=3.0, coef0=1.0):
            _ = kernel, alpha, gamma, degree, coef0
        spec = ToyKernelRidgeSpec(gamma=searched_f(1.0e-3, 1.0))
        with pytest.raises(ValueError):
            spec.compile(no_default)


class TestComposedEndToEnd:
    def test_tuple_of_searched_values(self, context):
        spec = ToyRidgeSpec(alpha=(searched_f(0.1, 1.0), searched_f(2.0, 3.0)))
        compiled = spec.compile(ToyRidge, **context)
        assert [
            name
            for name in names(compiled)
            if name.startswith("alpha")
        ] == ["alpha_@0", "alpha_@1"]
        for seed in range(5):
            compiled.seed(seed=seed)
            lo, hi = compiled.sample()["alpha"]
            assert 0.1 <= lo <= 1.0
            assert 2.0 <= hi <= 3.0

    def test_tuple_with_constant_element(self, context):
        spec = ToyRidgeSpec(alpha=(searched_f(0.1, 1.0), 0.8))
        assert spec.compile(ToyRidge, **context)
        assert compiled_alpha(spec, **context)[1] == 0.8

    def test_list_stays_a_list(self, context):
        spec = ToyRidgeSpec(alpha=[searched_f(0.1, 1.0), searched_f(2.0, 3.0)])
        assert isinstance(compiled_alpha(spec, **context), list)

    def test_custom_combine(self, context):
        spec = ToyRidgeSpec(alpha=Composed({
            "x": searched_i(1, 3),
            "y": searched_i(1, 3),
        }, lambda x, y: x * y))
        assert 1 <= compiled_alpha(spec, **context) <= 9

    def test_composed_value_is_gated_as_unit(self, context):
        spec = ToyKernelRidgeSpec(
            kernel=searched_c("rbf", "linear"),
            gamma=(searched_f(1.0e-3, 1.0), searched_f(1.0, 2.0)),
        )
        compiled = spec.compile(ToyKernelRidge, **context)
        for seed in range(30):
            compiled.seed(seed=seed)
            sample = compiled.sample()
            assert ("gamma" in sample) == (sample["kernel"] == "rbf")
            assert not any("@" in key for key in sample)

    def test_context_dependent_composer_end_to_end(self, context):
        @dataclass
        class Repeat:
            n: Derived | int
            def __call__(self, value):
                if not isinstance(self.n, int):
                    raise ValueError
                return [value] * self.n
        spec = ToyRidgeSpec(alpha=Composed({
            "value": searched_f(0.1, 1.0),
        }, Repeat(Derived(lambda **c: c["n_features"]))))
        assert len(compiled_alpha(spec, **context)) == context["n_features"]


def compiled_alpha(spec: Spec, **context):
    compiled = spec.compile(ToyRidge, **context)
    compiled.seed(seed=0)
    return compiled.sample()["alpha"]


class TestPicklability:
    def test_compiled_spec_survives_pickling(self, compiled_kridge: CompiledSpec):
        clone: CompiledSpec = pickle.loads(pickle.dumps(compiled_kridge))
        compiled_kridge.seed(seed=4)
        clone.seed(seed=4)
        assert clone.space == compiled_kridge.space
        assert clone.parser == compiled_kridge.parser
        assert clone.sample() == compiled_kridge.sample()

    def test_composed_parser_survives_pickling(self, context):
        spec = ToyRidgeSpec(alpha=(searched_f(0.1, 1.0), searched_f(2.0, 3.0)))
        compiled = spec.compile(ToyRidge, **context)
        clone: CompiledSpec = pickle.loads(pickle.dumps(compiled))
        compiled.seed(seed=1)
        clone.seed(seed=1)
        assert clone.sample() == compiled.sample()


def test_gate_naming_a_non_field_fails_at_compile(context):
    @dataclass(frozen=True, kw_only=True)
    class BrokenSpec(Spec):
        gates = MappingProxyType({"missing": Gate(Is("alpha", 1.0))})
        alpha: Any = DEFAULT
    with pytest.raises(KeyError):
        BrokenSpec().compile(ToyRidge, **context)
