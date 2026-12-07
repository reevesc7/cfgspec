"""Tests for 'gate()' using hand-built bindings (no 'Spec', no target class)."""
from graphlib import CycleError
import inspect

import pytest
from ConfigSpace.conditions import Condition, Conjunction, InCondition
from ConfigSpace.hyperparameters import Constant, Hyperparameter

from configspec import (
    DEFAULT,
    Composed,
    Field,
    Searched,
    searched_c,
    searched_i,
)
from configspec._binding import Binding, unbox
from configspec._fields import Const
from configspec._gating import Gate, gate
from configspec.rules import In, Is, Not


def target(a="x", b="y", c=1, d=2):
    """Signature stand-in: parameters with defaults."""
    _ = a, b, c, d


def bind(**fields: Field) -> dict[str, Binding]:
    return {name: field.bind(name) for name, field in fields.items()}


def names(hparams: list[Hyperparameter]) -> list[str]:
    return sorted(hparam.name for hparam in hparams)


def run(
    gates: dict[str, Gate],
    **fields: Field,
) -> tuple[list[Hyperparameter], list[Condition | Conjunction]]:
    return gate(gates, bind(**fields), inspect.signature(target).parameters)


def child() -> Searched:
    return searched_i(1, 5)


class TestUngated:
    def test_fields_without_gates_pass_through(self):
        hparams, conditions = run({}, a=searched_c("x", "y"), c=Const(3))
        assert names(hparams) == ["a", "c"] and conditions == []

    def test_default_fields_are_omitted(self):
        hparams, _ = run({}, a=DEFAULT)
        assert hparams == []


class TestSearchedParent:
    def test_partial_match_becomes_condition(self):
        hparams, conditions = run(
            {"c": Gate(In("a", frozenset({"x"})))},
            a=searched_c("x", "y"),
            c=child(),
        )
        assert names(hparams) == ["a", "c"]
        (condition,) = conditions
        assert isinstance(condition, InCondition)
        assert [unbox(v) for v in condition.values] == ["x"]

    def test_categorical_parent_produces_in_condition(self):
        _, conditions = run(
            {"c": Gate(Is("a", "x"))},
            a=searched_c("x", "y"),
            c=child(),
        )
        assert isinstance(conditions[0], InCondition)

    def test_numerical_parent_produces_other_condition(self):
        _, conditions = run(
            {"c": Gate(Is("a", 2))},
            a=searched_i(1, 3),
            c=child(),
        )
        assert isinstance(conditions[0], Condition)
        assert not isinstance(conditions[0], InCondition)

    def test_all_choices_match_means_no_condition(self):
        hparams, conditions = run(
            {"c": Gate(In("a", frozenset({"x", "y"})))},
            a=searched_c("x", "y"),
            c=child(),
        )
        assert "c" in names(hparams) and conditions == []

    def test_no_choices_match_drops_child(self):
        hparams, conditions = run(
            {"c": Gate(In("a", frozenset({"z"})))},
            a=searched_c("x", "y"),
            c=child(),
        )
        assert names(hparams) == ["a"] and conditions == []

    def test_narrowed_parent_filters_rule_values(self):
        hparams, _ = run(
            {"c": Gate(In("a", frozenset({"x"})))},
            a=searched_c("y"),
            c=child(),
        )
        assert "c" not in names(hparams)


class TestAbsentParent:
    """An unset parent defers to the target's signature default."""

    def test_default_satisfies_rule(self):
        hparams, conditions = run({"c": Gate(Is("a", "x"))}, c=child())
        assert names(hparams) == ["c"] and conditions == []

    def test_default_does_not_satisfy_rule(self):
        hparams, _ = run({"c": Gate(Is("a", "y"))}, c=child())
        assert hparams == []

    def test_explicit_default_marker_behaves_like_absent(self):
        hparams, _ = run({"c": Gate(Is("a", "x"))}, a=DEFAULT, c=child())
        assert names(hparams) == ["c"]

    def test_parent_without_signature_default_raises(self):
        def required(a, c=1): _ = a, c
        with pytest.raises(ValueError):
            gate(
                {"c": Gate(Is("a", "x"))},
                bind(c=child()),
                inspect.signature(required).parameters,
            )

    def test_set_parent_missing_from_signature_okay(self):
        run(
            {"c": Gate(Is("not_present", "x"))},
            not_present=searched_c("x", "y"),
            c=child(),
        )

    def test_unset_parent_missing_from_signature_raises(self):
        with pytest.raises(ValueError):
            run({"c": Gate(Is("not_present", "x"))}, c=child())


class TestPinnedParent:
    def test_pinned_matching_value_activates_unconditionally(self):
        hparams, conditions = run({"c": Gate(Is("a", "x"))}, a=Const("x"), c=child())
        assert "c" in names(hparams) and conditions == []

    def test_pinned_non_matching_value_drops_child(self):
        hparams, _ = run({"c": Gate(Is("a", "x"))}, a=Const("y"), c=child())
        assert names(hparams) == ["a"]


class TestDroppedParents:
    def test_child_of_dropped_parent_uses_its_sig_default(self):
        gates = {"b": Gate(Is("a", "z")), "c": Gate(Is("b", "y"))}
        hparams, conditions = run(
            gates,
            a=searched_c("x", "w"),
            b=searched_c("y", "q"),
            c=child(),
        )
        assert names(hparams) == ["a", "c"] and conditions == []

    def test_child_dropped_if_defaulting_parent_fails_rule(self):
        gates = {"b": Gate(Is("a", "z")), "c": Gate(Is("b", "q"))}
        hparams, _ = run(
            gates,
            a=searched_c("x", "w"),
            b=searched_c("y", "q"),
            c=child(),
        )
        assert names(hparams) == ["a"]

    def test_no_condition_references_missing_hparam(self):
        gates = {"b": Gate(Is("a", "z")), "c": Gate(In("b", frozenset({"y"})))}
        hparams, conditions = run(
            gates,
            a=searched_c("x", "w"),
            b=searched_c("y", "q"),
            c=child(),
        )
        present = set(names(hparams))
        for condition in conditions:
            assert isinstance(condition, Condition)
            assert {condition.child.name, condition.parent.name} <= present


class TestStructure:
    def test_parent_first_deterministic_output_order(self):
        gates = {"c": Gate(Is("b", 1)), "b": Gate(Is("a", "x"))}
        fields = dict(
            c=child(),
            b=searched_c(1, 2),
            a=searched_c("x", "y"),
            d=Const(0),
        )
        runs = [[hparam.name for hparam in run(gates, **fields)[0]] for _ in range(3)]
        assert runs[0] == runs[1] == runs[2]
        assert runs[0].index("a") < runs[0].index("b") < runs[0].index("c")

    def test_gate_for_missing_field_raises(self):
        with pytest.raises(KeyError, match="missing"):
            run({"missing": Gate(Is("a", "x"))}, a=searched_c("x", "y"))


class TestChains:
    def test_conditional_field_can_be_a_parent(self):
        gates = {"c": Gate(In("b", frozenset({1, 2}))), "b": Gate(Is("a", "x"))}
        hparams, conditions = run(
            gates,
            c=child(),
            b=searched_c(1, 2, 3),
            a=searched_c("x", "y"),
        )
        assert names(hparams) == ["a", "b", "c"]
        assert {condition.child.name for condition in conditions} == {"b", "c"}

    def test_result_is_independent_of_declaration_order(self):
        gates = {"c": Gate(Is("b", 1)), "b": Gate(Is("a", "x"))}
        forward = run(gates, a=searched_c("x", "y"), b=searched_c(1, 2), c=child())
        backward = run(gates, c=child(), b=searched_c(1, 2), a=searched_c("x", "y"))
        assert names(forward[0]) == names(backward[0])
        assert len(forward[1]) == len(backward[1])

    def test_cycle_is_detected(self):
        gates = {"a": Gate(Is("b", 1)), "b": Gate(Is("a", 1))}
        with pytest.raises(CycleError):
            run(gates, a=searched_c(1, 2), b=searched_c(1, 2))

    def test_composed_parent_cannot_gate(self):
        parent = Composed(
            {"0": searched_c("x", "y"), "1": searched_c("x", "y")},
            lambda **p: tuple(p.values()),
        )
        with pytest.raises(TypeError):
            run({"c": Gate(Is("a", "x"))}, a=parent, c=child())


class TestInactiveValue:
    def test_conatant_emitted_when_statically_inactive(self):
        hparams, _ = run(
            {"c": Gate(Is("a", "z"), inactive_value=0)},
            a=Const("x"),
            c=child(),
        )
        const = next(hparam for hparam in hparams if hparam.name == "c")
        assert isinstance(const, Constant)
        assert unbox(const.value) == 0

    def test_inactive_value_may_be_none(self):
        hparams, _ = run(
            {"c": Gate(Is("a", "z"), inactive_value=None)},
            a=Const("x"),
            c=child(),
        )
        const = next(hparam for hparam in hparams if hparam.name == "c")
        assert isinstance(const, Constant)
        assert unbox(const.value) is None

    def test_no_constant_when_child_is_active(self):
        hparams, _ = run(
            {"c": Gate(Is("a", "x"), inactive_value=0)},
            a=Const("x"),
            c=child(),
        )
        assert not any(
            isinstance(hparam, Constant)
            for hparam in hparams
            if hparam.name == "c"
        )

    def test_conditional_field_with_inactive_value_raises(self):
        with pytest.raises(ValueError):
            run(
                {"c": Gate(Is("a", "x"), inactive_value=0)},
                a=searched_c("x", "y"),
                c=child(),
            )

    def test_children_see_the_inactive_value(self):
        gates = {"b": Gate(Is("a", "z"), inactive_value="q"), "c": Gate(Is("b", "q"))}
        hparams, _ = run(gates, a=Const("x"), b=searched_c("y", None), c=child())
        assert "c" in names(hparams)


class TestComposedChild:
    def test_every_element_is_added_once_with_condition(self):
        composed = Composed({"lo": child(), "hi": child()}, lambda lo, hi: (lo, hi))
        hparams, conditions = run(
            {"c": Gate(Is("a", "x"))},
            a=searched_c("x", "y"),
            c=composed,
        )
        assert names(hparams) == ["a", "c_@hi", "c_@lo"]
        assert len(conditions) == 2


class TestConditionalParent:
    """ConfigSpace deactivates conditions with an inactive parent, but the target
    callable then sees the parent's signature default, which could otherwise be an
    activating value for the condition. 'gate()' must reject cases in which a parent
    is conditionally inactive when its signature default should activate a child.
    """

    def raises_when_default_would_activate_child(self):
        gates = {"b": Gate(Is("a", "x")), "c": Gate(Is("b", "y"))}
        with pytest.raises(ValueError, match="conditional"):
            run(gates, a=searched_c("x", "z"), b=searched_c("y", "q"), c=child())

    def test_not_rule_on_conditional_parent_raises(self):
        gates = {"b": Gate(Is("a", "x")), "c": Gate(Not("b", "q"))}
        with pytest.raises(ValueError):
            run(gates, a=searched_c("x", "z"), b=searched_c("y", "q"), c=child())

    def test_allowed_when_default_does_not_satisfy_rule(self):
        gates = {"b": Gate(Is("a", "x")), "c": Gate(Is("b", "q"))}
        hparams, conditions = run(
            gates,
            a=searched_c("x", "z"),
            b=searched_c("y", "q"),
            c=child(),
        )
        assert names(hparams) == ["a", "b", "c"]
        assert len(conditions) == 2

    def test_or_with_non_defaulting_leaf_okay(self):
        # When 'b' is inactive, the 'c' 'OrConjunction' falls through to 'd',
        # which is okay because 'c' would not be activated by 'b' default ("y").
        gates = {
            "b": Gate(Is("a", "x")),
            "c": Gate(Is("b", "q") | Is("d", "p")),
        }
        run(
            gates,
            a=searched_c("x", "z"),
            b=searched_c("y", "q"),
            c=child(),
            d=searched_c("p", "r"),
        )

    def test_and_with_default_leaf_raises(self):
        gates = {
            "b": Gate(Is("a", "x")),
            "c": Gate(Is("b", "y") & Is("d", "p")),
        }
        with pytest.raises(ValueError):
            run(
                gates,
                a=searched_c("x", "z"),
                b=searched_c("y", "q"),
                c=child(),
                d=searched_c("p", "r"),
            )

    def test_unconditional_parent_is_unaffected(self):
        gates = {"c": Gate(Is("b", "y"))}
        run(gates, b=searched_c("y", "q"), c=child())

    def test_transitive_conditional_parent_raises(self):
        # 'c' is conditional because 'b' is; 'd' rule is satisfied by 'c' default (1)
        gates = {
            "b": Gate(Is("a", "x")),
            "c": Gate(Is("b", "y")),
            "d": Gate(Is("c", 1)),
        }
        with pytest.raises(ValueError):
            run(
                gates,
                a=searched_c("x", "z"),
                b=searched_c("y", "q"),
                c=searched_c(1, 2),
                d=child(),
            )

    def test_pinned_parent_is_not_conditional(self):
        gates = {"c": Gate(Is("b", "y"))}
        hparams, _ = run(gates, b=Const("y"), c=child())
        assert "c" in names(hparams)
