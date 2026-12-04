import pickle

import pytest

from configspec.composers import (
    AsRange,
    AsSequence,
    SearchedOrValue,
    as_dict,
    sequence_tag,
)


@pytest.mark.parametrize("kind", [tuple, list])
def test_as_sequence_orders_by_tag(kind):
    parts = {sequence_tag(1): "b", sequence_tag(0): "a"}
    assert AsSequence(kind)(**parts) == kind(["a", "b"])


def test_as_range_default_kind():
    assert AsRange()(1.0, 2.0) == (1.0, 3.0)


def test_as_range_list_kind():
    assert AsRange(list)(1, 2) == [1, 3]


def test_as_range_clamps_to_hi_bound():
    assert AsRange()(1.0, 5.0, hi_bound=4.0) == (1.0, 4.0)


def test_searched_or_value():
    composer = SearchedOrValue("fallback")
    assert composer(searched=3, active=True) == 3
    assert composer(searched=3, active=False) == "fallback"


def test_as_dict():
    assert as_dict(a=1, b=2) == {"a": 1, "b": 2}


@pytest.mark.parametrize("composer", [AsSequence(tuple), AsRange(), SearchedOrValue(3)])
def test_composers_pickle(composer):
    assert pickle.loads(pickle.dumps(composer)) == composer
