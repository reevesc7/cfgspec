# cfgspec

Specification logic for
[ConfigSpace](https://github.com/automl/ConfigSpace)

[![CI](https://github.com/reevesc7/cfgspec/actions/workflows/ci.yml/badge.svg)](https://github.com/reevesc7/cfgspec/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cfgspec.svg)](https://pypi.org/project/cfgspec/)
[![Python](https://img.shields.io/pypi/pyversions/cfgspec.svg)](https://pypi.org/project/cfgspec/)
[![License](https://img.shields.io/pypi/l/cfgspec.svg)](https://github.com/reevesc7/cfgspec/blob/main/COPYING.LESSER)

## Overview

cfgspec provides an interface for ConfigSpace which allows for conditions
to be defined separately from hyperparameters.
Conditions may be specified in one place (a `Spec`) and used to define many
different `ConfigurationSpace`.
This facilitates defining many distinct spaces for a single target.

For example, there may be several desirable hyperparameter ranges for a given
scikit-learn model, each serving a different problem space:

```python
from dataclasses import dataclass
from typing import Callable
from cfgspec import (DEFAULT, Derived, Field, Gate, Spec,
    searched_c, searched_f, searched_i)
from cfgspec.rules import In, Is


# Define the spec.
@dataclass(frozen=True, kw_only=True)
class SVCSpec(Spec):
    # Gates determine legal value combinations.
    gates = frozendict({
        "degree": Gate(Is("kernel", "poly")),
        "gamma": Gate(In("kernel", ("rbf", "poly", "sigmoid"))),
        "coef0": Gate(In("kernel", ("poly", "sigmoid"))),
    })

    # Fields determine the names and accepted types of arguments.
    # 'DEFAULT' falls back to the signature defaults of the target.
    C: Field | float = DEFAULT
    kernel: Field | str | Callable = DEFAULT
    degree: Field | int = DEFAULT
    gamma: Field | float | str = DEFAULT
    coef0: Field | float = DEFAULT
    shrinking: Field | bool = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT


# Instances of the Spec dictate valid search ranges...

# ...for text classification.
SVC_TEXT = SVCSpec(
    C=searched_f(1e-3, 1e3, log=True),
    kernel="linear",
)

# ...for tabular data.
SVC_TABULAR = SVCSpec(
    C=searched_f(1e-2, 1e3, log=True),
    kernel=searched_c("rbf", "poly"),
    degree=searched_i(2, 4),
    gamma=searched_f(1e-4, 1e1, log=True),
)

# ...for image/embedding features.
SVC_EMBEDDING = SVCSpec(
    C=searched_f(1e-1, 1e2, log=True),
    kernel="rbf",
    # Gamma range, determined by context kwargs at compile time.
    gamma=searched_f(
        Derived(lambda **ctx: 0.1 / ctx["n_features"]),
        Derived(lambda **ctx: 10.0 / ctx["n_features"]),
        log=True,
    ),
)
```

cfgspec also streamlines defining spaces with complex, nested arguments.

In raw ConfigSpace, arguments with complex types (e.g., tuples, lists, NumPy arrays)
typically require defining one or more extra `Hyperparameter` which must be extracted
from any resulting `Configuration` and converted to the complex type.
cfgspec automatically generates extra `Hyperparameter` and parsers for such
cases.
Developers need only define a callable to construct the complex value:

```python
from cfgspec import Composed, searched_f, searched_i
from .foo import MLPClassifierSpec


# Define a composer.
def block(n_layers: int, layers_size: int) -> list[int]:
    return [layers_size] * n_layers


# Invoke the composer in instantiations with 'Composed'.
MLP_TABULAR = MLPClassifierSpec(
    # Decomposes to two 'int' hyperparameters for sampling
    # and uses the above 'block()' to recompose to 'list[int]'.
    hidden_layer_sizes=Composed({
        "n_layers": searched_i(1, 3),
        "layers_size": searched_i(8, 128, log=True),
    }, block),
    alpha=searched_f(1e-5, 1e-1, log=True),
)
```

Compiling a `ConfigurationSpace` and the parser thereof is straightforward:

```python
from ConfigSpace import ConfigurationSpace
from cfgspec import KwargParser
from sklearn.neural_network import MLPClassifier
from .bar import MLP_TABULAR


# Create a modified instance, if desired.
mlp_tabular = MLP_TABULAR.replace(solver="sgd")


# Compile against a target callable and optional context.
compiled = mlp_tabular.compile(
    MLPClassifier,
    # Context kwargs.
    n_features=64,
    n_samples=1000,
    random_state=42,
)

assert compiled.target is MLPClassifier
assert isinstance(compiled.space, ConfigurationSpace)
assert isinstance(compiled.parser, KwargParser)


# Sample and post-process search spaces directly from the result.
compiled.seed(271828)
mlp = compiled.target(**compiled.sample())
```

## Installation

cfgspec is available on PyPI.

```
pip install cfgspec
```

```
uv add cfgspec
```
