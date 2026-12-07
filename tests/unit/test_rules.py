"""Tests for rule algebra, evaluated directly against a lookup (no 'gate()')."""
import pytest
from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import (
    AndConjunction,
    EqualsCondition,
    GreaterThanCondition,
    InCondition,
    LessThanCondition,
    NotEqualsCondition,
    OrConjunction,
)
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Hyperparameter,
)

from configspec import (
    Field,
    searched_c,
    searched_f,
    searched_i,
)
from configspec._binding import unbox
from configspec._fields import Const
from configspec.rules import (
    AllOf,
    AnyOf,
    Gt,
    In,
    Is,
    IsInstance,
    Lt,
    Not,
    Rule,
)


def hparam(field: Field, name: str) -> Hyperparameter:
    (hparam,) = field.bind(name).hparams
    return hparam


def categorical(name: str, *items) -> CategoricalHyperparameter:
    hp = hparam(searched_c(*items), name)
    assert isinstance(hp, CategoricalHyperparameter)
    return hp


def const(name: str, value):
    return hparam(Const(value), name)


CHILD = hparam(searched_i(1, 5), "child")


def lookup_of(*hparams):
    table = {hparam.name: hparam for hparam in hparams}
    return table.__getitem__


def values_of(condition: InCondition) -> list:
    return [unbox(value) for value in condition.values]


def test_rule_is_abstract():
    with pytest.raises(TypeError):
        Rule() # type: ignore


class TestIn:
    def test_partial_match_is_an_in_condition(self):
        rule = In("a", frozenset({"x"}))
        out = rule.is_active(CHILD, lookup_of(categorical("a", "x", "y")))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x"]
        rule = In("a", frozenset({"x", 1}))
        out = rule.is_active(CHILD, lookup_of(categorical("a", "x", 1, 2)))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x", 1]
        out = rule.is_active(CHILD, lookup_of(
            hparam(searched_i(1, 3), "a")
        ))
        assert isinstance(out, InCondition)
        assert values_of(out) == [1]

    def test_values_follow_parent_choice_order(self):
        rule = In("a", frozenset({"z", "x"}))
        out = rule.is_active(CHILD, lookup_of(categorical("a", "x", "y", "z")))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x", "z"]

    def test_all_choices_match_is_true(self):
        rule = In("a", frozenset({"x", "y"}))
        assert rule.is_active(CHILD, lookup_of(categorical("a", "x", "y"))) is True
        rule = In("a", frozenset({1, 2, 3}))
        assert rule.is_active(CHILD, lookup_of(hparam(searched_i(1, 2), "a"))) is True

    def test_no_choices_match_is_false(self):
        rule = In("a", frozenset({"q"}))
        assert rule.is_active(CHILD, lookup_of(categorical("a", "x", "y"))) is False
        assert rule.is_active(CHILD, lookup_of(hparam(searched_i(1, 2), "a"))) is False

    def test_constant_parent_folds_statically(self):
        rule = In("a", frozenset({"x"}))
        assert rule.is_active(CHILD, lookup_of(const("a", "x"))) is True
        assert rule.is_active(CHILD, lookup_of(const("a", "y"))) is False

    def test_none_valued_constant_parent(self):
        rule = In("a", frozenset({None}))
        assert rule.is_active(CHILD, lookup_of(const("a", None))) is True


class TestIs:
    def test_partial_match_is_an_in_condition_with_one_value(self):
        out = Is("a", "x").is_active(CHILD, lookup_of(categorical("a", "x", "y")))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x"]

    def test_static_categorical_outcomes(self):
        assert Is("a", "x").is_active(CHILD, lookup_of(const("a", "x"))) is True
        assert Is("a", "x").is_active(CHILD, lookup_of(const("a", "y"))) is False
        assert Is("a", "q").is_active(CHILD, lookup_of(
            categorical("a", "x", "y")
        )) is False

    def test_static_numerical_outcomes(self):
        assert Is("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(2, 10), "a")
        )) is False
        assert Is("a", "x").is_active(CHILD, lookup_of(
            hparam(searched_i(2, 10), "a")
        )) is False

    def test_single_choice_parent_matching_is_true(self):
        assert Is("a", "x").is_active(CHILD, lookup_of(categorical("a", "x"))) is True

    def test_numerical_parent_becomes_eq_condition(self):
        out = Is("a", 1).is_active(CHILD, lookup_of(hparam(searched_i(1, 3), "a")))
        assert isinstance(out, EqualsCondition)
        assert out.value == 1


class TestNot:
    def test_partial_match_is_an_in_condition(self):
        out = Not("a", "x").is_active(CHILD, lookup_of(categorical("a", "x", "y", 1)))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["y", 1]

    def test_static_categorical_outcomes(self):
        assert Not("a", "x").is_active(CHILD, lookup_of(const("a", "x"))) is False
        assert Not("a", "x").is_active(CHILD, lookup_of(const("a", "y"))) is True
        assert Not("a", "q").is_active(CHILD, lookup_of(
            categorical("a", "x", "y")
        )) is True

    def test_static_numerical_outcomes(self):
        assert Not("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(2, 10), "a")
        )) is True
        assert Not("a", "x").is_active(CHILD, lookup_of(
            hparam(searched_i(2, 10), "a")
        )) is True

    def test_numerical_parent_becomes_ne_condition(self):
        out = Not("a", 1).is_active(CHILD, lookup_of(hparam(searched_i(1, 3), "a")))
        assert isinstance(out, NotEqualsCondition)
        assert out.value == 1


class TestIsInstance:
    def test_partial_match(self):
        out = IsInstance("a", str).is_active(CHILD, lookup_of(
            categorical("a", "x", None, 3)
        ))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x"]

    def test_tuple_of_types(self):
        out = IsInstance("a", (str, int)).is_active(CHILD, lookup_of(
            categorical("a", "x", None, 3)
        ))
        assert isinstance(out, InCondition)
        assert values_of(out) == ["x", 3]

    def test_static_categorical_outcomes(self):
        assert IsInstance("a", str).is_active(CHILD, lookup_of(
            categorical("a", "x", "y")
        )) is True
        assert IsInstance("a", int).is_active(CHILD, lookup_of(
            categorical("a", "x", "y")
        )) is False

    def test_static_numerical_outcomes(self):
        assert IsInstance("a", int).is_active(CHILD, lookup_of(
            hparam(searched_i(1, 3), "a")
        )) is True
        assert IsInstance("a", int).is_active(CHILD, lookup_of(
            hparam(searched_f(1, 3), "a")
        )) is False


class TestGt:
    def test_partial_match(self):
        out = Gt("a", 1).is_active(CHILD, lookup_of(
            categorical("a", 1, 3)
        ))
        assert isinstance(out, InCondition)
        assert values_of(out) == [3]

    def test_static_categorical_outcomes(self):
        assert Gt("a", 0).is_active(CHILD, lookup_of(
            categorical("a", 1, 3, 2)
        )) is True
        assert Gt("a", 3).is_active(CHILD, lookup_of(
            categorical("a", 1, 3, 2)
        )) is False

    def test_static_numerical_outcomes(self):
        assert Gt("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(-1, 1), "a")
        )) is False
        assert Gt("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(2, 10), "a")
        )) is True

    def test_numerical_parent_becomes_gt_condition(self):
        out = Gt("a", 1).is_active(CHILD, lookup_of(hparam(searched_i(1, 3), "a")))
        assert isinstance(out, GreaterThanCondition)
        assert out.value == 1


class TestLt:
    def test_partial_match(self):
        out = Lt("a", 3).is_active(CHILD, lookup_of(
            categorical("a", 1, 3)
        ))
        assert isinstance(out, InCondition)
        assert values_of(out) == [1]

    def test_static_categorical_outcomes(self):
        assert Lt("a", 4).is_active(CHILD, lookup_of(
            categorical("a", 1, 3, 2)
        )) is True
        assert Lt("a", 1).is_active(CHILD, lookup_of(
            categorical("a", 1, 3, 2)
        )) is False

    def test_static_numerical_outcomes(self):
        assert Lt("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(1, 2), "a")
        )) is False
        assert Lt("a", 1).is_active(CHILD, lookup_of(
            hparam(searched_i(-4, 0), "a")
        )) is True

    def test_numerical_parent_becomes_gt_condition(self):
        out = Lt("a", 2).is_active(CHILD, lookup_of(hparam(searched_i(1, 3), "a")))
        assert isinstance(out, LessThanCondition)
        assert out.value == 2


class TestCombinators:
    A_IN_X = In("a", frozenset({"x"}))
    B_IN_Y = In("b", frozenset({"y"}))

    def lookup(self, b: Hyperparameter | None = None):
        return lookup_of(
            categorical("a", "x", "z"),
            b or categorical("b", "y", "w"),
        )

    def test_operators_build_combinators(self):
        assert isinstance(self.A_IN_X & self.B_IN_Y, AllOf)
        assert isinstance(self.A_IN_X | self.B_IN_Y, AnyOf)

    def test_and_of_two_conditions(self):
        out = (self.A_IN_X & self.B_IN_Y).is_active(CHILD, self.lookup())
        assert isinstance(out, AndConjunction)

    def test_or_of_two_conditions(self):
        out = (self.A_IN_X | self.B_IN_Y).is_active(CHILD, self.lookup())
        assert isinstance(out, OrConjunction)

    def test_and_with_a_false_is_false(self):
        out = (self.A_IN_X & self.B_IN_Y).is_active(CHILD, self.lookup(const("b", "w")))
        assert out is False

    def test_and_with_a_true_reduces_to_the_other_condition(self):
        out = (self.A_IN_X & self.B_IN_Y).is_active(CHILD, self.lookup(const("b", "y")))
        assert isinstance(out, InCondition)

    def test_or_with_a_true_is_true(self):
        out = (self.A_IN_X | self.B_IN_Y).is_active(CHILD, self.lookup(const("b", "y")))
        assert out is True

    def test_or_with_a_false_reduces_to_the_other_condition(self):
        out = (self.A_IN_X | self.B_IN_Y).is_active(CHILD, self.lookup(const("b", "w")))
        assert isinstance(out, InCondition)

    def test_all_static_true_and_false(self):
        lookup = lookup_of(const("a", "x"), const("b", "y"))
        assert (self.A_IN_X & self.B_IN_Y).is_active(CHILD, lookup) is True
        assert (self.A_IN_X | self.B_IN_Y).is_active(CHILD, lookup) is True
        lookup = lookup_of(const("a", "z"), const("b", "w"))
        assert (self.A_IN_X & self.B_IN_Y).is_active(CHILD, lookup) is False
        assert (self.A_IN_X | self.B_IN_Y).is_active(CHILD, lookup) is False

    def test_parents_are_collected_recursively(self):
        rule = AllOf((Is("a", 1), AnyOf((Not("b", 2), In("c", frozenset({3}))))))
        assert rule.parents() == {"a", "b", "c"}

    def test_chained_operators_produce_valid_space(self):
        # 'a & b & c' nests 'AllOf' in 'AllOf'
        rule = In("a", frozenset({"x"})) & In("b", frozenset({"y"})) & Is("d", "p")
        parents = [
            categorical("a", "x", "z"),
            categorical("b", "y", "w"),
            categorical("d", "p", "q"),
        ]
        condition = rule.is_active(CHILD, lookup_of(*parents))
        assert not isinstance(condition, bool)
        space = ConfigurationSpace()
        space.add(CHILD, *parents, condition)
        space.sample_configuration()

    def test_or_inside_and_produces_valid_space(self):
        rule = Is("a", "x") & (Is("b", "y") | Is("b", "p"))
        parents = [
            categorical("a", "x", "z"),
            categorical("b", "y", "w"),
            categorical("d", "p", "q"),
        ]
        condition = rule.is_active(CHILD, lookup_of(*parents))
        assert not isinstance(condition, bool)
        space = ConfigurationSpace()
        space.add(CHILD, *parents, condition)
        space.sample_configuration()
