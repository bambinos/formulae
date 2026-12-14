import pytest

import numpy as np
import pandas as pd

from formulae import design_matrices
from formulae.terms import Variable


def test_variable_str():

    assert str(Variable("a")) == "Variable(a)"
    assert str(Variable("a", "hi")) == "Variable(a, reference='hi')"

    assert repr(Variable("a")) == str(Variable("a"))
    assert repr(Variable("a", "hi")) == str(Variable("a", "hi"))


def test_variable_unrecognized_type():
    with pytest.raises(ValueError):
        Variable("x").set_type({"x": 1})

    with pytest.raises(ValueError):
        Variable("x").set_type({"x": [1, 2]})

    with pytest.raises(ValueError):
        Variable("x").set_type({"x": {"a": 1}})


def test_variable_set_data_errors():
    x = Variable("x")
    with pytest.raises(ValueError):
        x.set_data(True)

    with pytest.raises(ValueError):
        x.kind = "hello"
        x.set_data(True)

    with pytest.raises(Exception):
        x.kind = "categoric"
        x.set_data(True)


def test_variable_eval_numeric():
    x = Variable("x")
    arr = np.array([1, 2, 3, 4])
    series = pd.Series([1, 2, 3, 4])

    x.eval_numeric(arr)
    assert np.array_equal(x.value, arr)

    x.eval_numeric(series)
    assert np.array_equal(x.value, arr)

    with pytest.raises(ValueError):
        x.eval_numeric([1, 2, 3])


def test_matrix_variable_single_column():
    """A single selected column stays two-dimensional even for a single observation."""
    data = pd.DataFrame({"x 1": [10, 20]})

    common = design_matrices("0 + sensors", data, terms={"sensors": ["x 1"]}).common
    term = common.terms["sensors"]
    (component,) = term.components
    new = term.eval_new_data(data.iloc[[1]])

    assert component.kind == "numeric"
    assert component.labels == ["x 1"]
    assert term.data.shape == (2, 1)
    np.testing.assert_array_equal(component.value, [[10], [20]])
    np.testing.assert_array_equal(new, [[20]])
    assert not hasattr(Variable("x"), "columns")
