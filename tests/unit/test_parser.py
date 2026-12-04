import pickle

import pytest

from configspec import KwargParser
from configspec.binding import ComposedArg, wrap
from configspec.composers import AsSequence


def arg(name="rng", tags=("0", "1")):
    return ComposedArg(name, tags, AsSequence(tuple))


def test_unwraps_plain_values():
    parser = KwargParser()
    assert parser({"a": wrap(None), "b": 3}) == {"a": None, "b": 3}


def test_combines_tagged_keys_and_removes_them():
    parsed = KwargParser((arg(),))({"rng_@0": 1, "rng_@1": 2, "other": 5})
    assert parsed == {"rng": (1, 2), "other": 5}


def test_absent_tags_leave_the_argument_out():
    assert KwargParser((arg(),))({"other": 5}) == {"other": 5}


def test_partial_tags_raise():
    with pytest.raises(ValueError):
        KwargParser((arg(),))({"rng_@0": 1})


def test_nested_args_apply_innermost_first():
    inner = ComposedArg("o_@in", ("0",), AsSequence(list))
    outer = ComposedArg("o", ("in", "y"), lambda **p: p)
    parsed = KwargParser((inner, outer))({"o_@in_@0": 1, "o_@y": 2})
    assert parsed == {"o": {"in": [1], "y": 2}}


def test_does_not_mutate_input():
    kwargs = {"rng_@0": 1, "rng_@1": 2}
    KwargParser((arg(),))(kwargs)
    assert kwargs == {"rng_@0": 1, "rng_@1": 2}


def test_parser_pickles():
    parser = KwargParser((arg(),))
    assert pickle.loads(pickle.dumps(parser)) == parser
