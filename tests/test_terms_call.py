import pytest

import numpy as np
import pandas as pd

from formulae import design_matrices
from formulae.environment import Environment
from formulae.parser import Parser
from formulae.scanner import Scanner
from formulae.terms import Call
from formulae.terms.call_resolver import CallResolver


def call(expr):
    """Replicates the series of steps that occur when parsing a function call."""
    return Call(CallResolver(Parser(Scanner(expr).scan(False)).parse()).resolve())


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("10", set()),
        ("n", {"n"}),
        ("n + 2", {"n"}),
        ("n + extra", {"n", "extra"}),
        ("n + n", {"n"}),
        ("np.maximum(n, extra)", {"n", "extra"}),
        ("5 + 5", set()),
        ("f(-n, bound=g(`my column`), label='text')", {"n", "my column"}),
    ],
)
def test_argument_var_names(expression, expected):
    """Collect distinct names from a positional argument without evaluating the call."""
    component = call(f"prop(y, {expression})")

    names = component.call.args[1].var_names

    assert names == expected
    assert component.var_names == component.call.var_names == {"y"} | expected


@pytest.mark.parametrize(
    "text, variable_name, is_literal, names",
    [
        ("n", "n", False, {"n"}),
        ("`my column`", "my column", False, {"my column"}),
        ("n + 2", None, False, {"n"}),
        ("-n", None, False, {"n"}),
        ("center(n)", None, False, {"n"}),
        ("np.max(n)", None, False, {"n"}),
        ("10", None, True, set()),
        ("-5", None, True, set()),
        ("+2.5", None, True, set()),
        ("-(+2)", None, True, set()),
        ("None", None, True, set()),
        ("'text'", None, True, set()),
        ("True", None, True, set()),
        ("-True", None, False, set()),
        ("+'text'", None, False, set()),
        ("5 + 5", None, False, set()),
        ("-(5 + 5)", None, False, set()),
        ("f(1)", None, False, set()),
    ],
)
def test_argument_syntax(text, variable_name, is_literal, names):
    """Classify argument syntax without resolving names or computing values."""
    component = call(f"f({text})")

    expression = component.get_argument(0)

    assert expression.variable_name == variable_name
    assert expression.is_literal is is_literal
    assert expression.var_names == names


def test_named_argument_var_names():
    """Include environment references and prefer matching data columns during evaluation."""
    component = call("prop(y, trials=n + extra)")
    component.is_response = True
    data = pd.DataFrame({"y": [1, 2], "n": [3, 4]})
    env = Environment([{"n": 100, "extra": 2}])

    component.set_type(data, env)
    component.set_data()
    names = component.call.kwargs["trials"].var_names

    assert names == {"n", "extra"}
    assert component.argument_data_names("trials") == {"n"}
    np.testing.assert_array_equal(component.value[:, 1], [5, 6])


def test_argument_data_names():
    """Include both fitted columns even when the environment defines the same names."""
    data = pd.DataFrame({"y": [1, 2], "n": [3, 4], "extra": [1, 3]})
    response = design_matrices(
        "prop(y, n + extra) ~ 1", data, extra_namespace={"n": 100, "extra": 2}
    ).response
    component = response.term.term.components[0]

    assert component.argument_data_names(1) == {"n", "extra"}
    assert component.argument_data_names("successes") == {"y"}
    np.testing.assert_array_equal(response.design_matrix[:, 1], [4, 7])


def test_direct_environment_name():
    """A direct name can refer to the environment instead of a column."""
    data = pd.DataFrame({"y": [1, 2]})
    response = design_matrices("prop(y, total) ~ 1", data, extra_namespace={"total": 3}).response
    component = response.term.term.components[0]

    assert component.get_argument("trials").variable_name == "total"
    assert component.argument_data_names("trials") == set()


def test_get_argument_preserves_nested_state():
    """Select the fitted expression without running either function again."""
    calls = []

    def record(x):
        calls.append("record")
        return x

    def weighted(y, weights):
        calls.append("weighted")
        return y * weights

    data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
    response = design_matrices("weighted(y, record(center(n))) ~ 1", data).response
    component = response.term.term.components[0]

    expression = component.get_argument("weights")

    assert expression is component.get_argument(1)
    assert expression.var_names == {"n"}
    assert expression.variable_name is None
    assert not expression.is_literal
    assert component.argument_data_names("weights") == {"n"}
    assert calls == ["record", "weighted"]

    result = component.evaluate_argument("weights", pd.DataFrame({"n": [7, 8, 9]}))

    np.testing.assert_array_equal(result, [3, 4, 5])
    assert calls == ["record", "weighted", "record"]


def test_get_reordered_keywords():
    """Resolve explicit keywords independently of their order."""
    data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
    response = design_matrices("p(trials=n, successes=y) ~ 1", data).response
    component = response.term.term.components[0]

    assert component.get_argument("successes").var_names == {"y"}
    assert component.get_argument("trials").var_names == {"n"}
    with pytest.raises(IndexError):
        component.get_argument(0)


def test_get_variadic_arguments():
    """Keep positional order and repetitions and distinguish omitted and explicit None."""

    def counts(*columns, n=None):
        return np.column_stack(columns)

    data = pd.DataFrame({"a": [1], "b": [2]})
    omitted = design_matrices("counts(b, a, b) ~ 1", data).response.term.term.components[0]
    explicit = design_matrices("counts(a, n=None) ~ 1", data).response.term.term.components[0]

    expressions = [omitted.get_argument(i) for i in range(3)]

    assert expressions == omitted.call.args
    assert [expr.var_names for expr in expressions] == [{"b"}, {"a"}, {"b"}]
    assert explicit.get_argument("n").is_literal
    assert explicit.evaluate_argument("n", data) is None
    with pytest.raises(KeyError, match="n"):
        omitted.get_argument("n")
    with pytest.raises(KeyError, match="unknown"):
        omitted.get_argument("unknown")
    with pytest.raises(ValueError, match="Select a single argument"):
        omitted.get_argument("columns")
    with pytest.raises(IndexError):
        omitted.get_argument(3)


def test_callee_metadata():
    """Expose metadata from a custom function independently of its result kind."""

    def double(x):
        return 2 * x

    double.units = "meters"
    data = pd.DataFrame({"x": [1, 3]})
    response = design_matrices("double(x) ~ 1", data).response
    component = response.term.term.components[0]

    assert component.callee is double
    assert component.callee.units == "meters"
    assert component.kind == "numeric"


def test_fitted_callee():
    """Reuse the fitted instance for parameter selection and inspecting learned levels."""
    instances = []

    class Grouped:
        __stateful_transform__ = True

        def __init__(self):
            instances.append(self)

        def __call__(self, values, by):
            self.levels = sorted(by.unique())
            return values

    data = pd.DataFrame({"x": [1, 3], "g": ["b", "a"]})
    response = design_matrices("Grouped(x, g) ~ 1", data).response
    component = response.term.term.components[0]

    assert component.get_argument("by").variable_name == "g"
    assert component.callee.levels == ["a", "b"]
    assert instances == [component.callee]


def test_get_argument_without_signature():
    """Select an index or explicit keyword even for a NumPy ufunc."""
    data = pd.DataFrame({"x": [1, 3]})
    response = design_matrices("np.maximum(x, 2, where=True) ~ 1", data).response
    component = response.term.term.components[0]

    assert component.callee is np.maximum
    assert component.get_argument(0).var_names == {"x"}
    assert component.evaluate_argument("where", data) is True


def test_argument_evaluation_error():
    """Propagate errors raised inside a selected argument."""

    def check(x):
        if x.min() < 0:
            raise KeyError("negative input")
        return x

    data = pd.DataFrame({"x": [1]})
    response = design_matrices("I(check(x)) ~ 1", data).response
    component = response.term.term.components[0]

    with pytest.raises(KeyError, match="negative input"):
        component.evaluate_argument("x", pd.DataFrame({"x": [-1]}))


def test_call_str():

    assert str(call("f(x)")) == "Call(f(x))"
    assert str(call("module.function(x, y)")) == "Call(module.function(x, y))"

    assert str(call("f(x)")) == repr(call("f(x)"))
    assert str(call("module.function(x, y)")) == repr(call("module.function(x, y)"))


def test_call_unrecognized_type():
    f = lambda x: x
    env = Environment.capture()
    with pytest.raises(ValueError):
        call("f(x)").set_type({"x": 1}, env)

    with pytest.raises(ValueError):
        call("x").set_type({"x": [1, 2]}, env)

    with pytest.raises(ValueError):
        call("x").set_type({"x": set([5, 6])}, env)


def test_call_set_data_errors():
    f = lambda x: x
    x = call("f(x)")

    with pytest.raises(ValueError):
        x.set_data(True)

    with pytest.raises(ValueError):
        x.kind = "hello"
        x.set_data(True)

    with pytest.raises(Exception):
        x.kind = "categoric"
        x.set_data(True)


def test_call_eval_numeric():
    f = lambda x: x
    x = call("f(x)")

    arr = np.array([1, 2, 3, 4])
    series = pd.Series([1, 2, 3, 4])

    x.eval_numeric(arr)
    assert np.array_equal(x.value, arr)

    x.eval_numeric(series)
    assert np.array_equal(x.value, arr)

    with pytest.raises(ValueError):
        x.eval_numeric([1, 2, 3])
