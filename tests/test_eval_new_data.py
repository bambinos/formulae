import re

import pytest

import numpy as np
import pandas as pd

from formulae.config import config
from formulae.environment import Environment
from formulae.parser import Parser
from formulae.scanner import Scanner
from formulae.terms import Variable, Call
from formulae.matrices import design_matrices

from formulae.terms.call_resolver import LazyCall, LazyVariable


@pytest.fixture
def data():
    from os.path import dirname, join

    data_dir = join(dirname(__file__), "data")
    data = pd.read_csv(join(data_dir, "original.csv"))
    return data


@pytest.fixture
def data2():
    from os.path import dirname, join

    data_dir = join(dirname(__file__), "data")
    data = pd.read_csv(join(data_dir, "new.csv"))
    return data


@pytest.mark.parametrize(
    "formula, fitted, expected",
    [
        ("prop(y, 10)", [10, 10], [10, 10, 10]),
        ("p(y, n)", [4, 6], [8, 3, 5]),
        ("proportion(y, n + 2)", [6, 8], [10, 5, 7]),
        ("prop(y, n + extra)", [9, 7], [9, 10, 8]),
        ("prop(y, np.maximum(n, extra))", [5, 6], [8, 7, 5]),
        ("prop(y, 5 + 5)", [10, 10], [10, 10, 10]),
        ("prop(y, trials=n + 2)", [6, 8], [10, 5, 7]),
        ("p(trials=n, successes=y)", [4, 6], [8, 3, 5]),
        ("prop(y, center(n) + 5)", [4, 6], [8, 3, 5]),
    ],
)
def test_proportion_trials_on_new_data(formula, fitted, expected):
    """Evaluate only the trial expression on new rows, reusing fitted transformations."""
    data = pd.DataFrame({"y": [1, 2], "n": [4, 6], "extra": [5, 1], "x": [0, 1]})
    new_data = pd.DataFrame({"n": [8, 3, 5], "extra": [1, 7, 3]})

    response = design_matrices(f"{formula} ~ x", data).response
    trials = response.evaluate_new_data(new_data)

    np.testing.assert_array_equal(response.design_matrix, np.column_stack(([1, 2], fitted)))
    np.testing.assert_array_equal(trials, expected)


@pytest.mark.parametrize("formula, component_type", [("y", Variable), ("center(y)", Call)])
def test_response_component(formula, component_type):
    """Expose the original fitted component for either form of response."""
    data = pd.DataFrame({"y": [1, 2]})

    response = design_matrices(f"{formula} ~ 1", data).response

    assert isinstance(response.component, component_type)
    assert response.component is response.term.term.components[0]


def test_response_rejects_multiple_components():
    """Reject a compound response instead of picking one component."""
    data = pd.DataFrame({"y": [1, 2], "x": [3, 4]})

    with pytest.raises(ValueError, match="only one component"):
        design_matrices("y:x ~ 1", data)


def test_evaluate_proportion_response():
    """Evaluate both proportion columns without changing trials-only prediction."""
    data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
    response = design_matrices("prop(y, n + 2) ~ 1", data).response
    new = pd.DataFrame({"y": [2, 3], "n": [7, 9]})

    result = response.evaluate_response(new)

    np.testing.assert_array_equal(result, [[2, 9], [3, 11]])
    np.testing.assert_array_equal(response.design_matrix, [[1, 5], [2, 7]])
    np.testing.assert_array_equal(response.evaluate_new_data(new[["n"]]), [9, 11])


@pytest.mark.parametrize(
    "y, n, message",
    [
        (0.5, 2, "'successes' must be"),
        (1, 2.5, "'trials' must be"),
        (3, 2, "'successes' cannot be greater"),
    ],
)
def test_evaluate_response_checks_proportions(y, n, message):
    """Apply the original proportion validations to new observations."""
    data = pd.DataFrame({"y": [1], "n": [3]})
    response = design_matrices("p(trials=n, successes=y) ~ 1", data).response

    with pytest.raises(ValueError, match=message):
        response.evaluate_response(pd.DataFrame({"y": [y], "n": [n]}))


def test_evaluate_numeric_response():
    """Evaluate a simple response as a vector without requiring predictors."""
    data = pd.DataFrame({"x": [1, 2], "y": [3, 5]})
    response = design_matrices("y ~ x", data).response

    result = response.evaluate_response(pd.DataFrame({"y": [7]}))

    np.testing.assert_array_equal(result, [7])
    np.testing.assert_array_equal(response.design_matrix, [3, 5])


def test_evaluate_matrix_response():
    """Reuse the fitted mean in a custom multicolumn response."""

    def pair(x, y):
        return np.column_stack((x, y))

    data = pd.DataFrame({"x": [2, 4], "y": [5, 6]})
    response = design_matrices("pair(center(x), y) ~ 1", data).response
    new = pd.DataFrame({"x": [7], "y": [8]})

    result = response.evaluate_response(new)

    np.testing.assert_array_equal(result, [[4, 8]])
    np.testing.assert_array_equal(response.design_matrix, [[-1, 5], [1, 6]])


def test_evaluate_stateful_response():
    """Retain the learned column order when the new data omit a level."""

    class Indicators:
        __stateful_transform__ = True

        def __init__(self):
            self.levels = None

        def __call__(self, x):
            if self.levels is None:
                self.levels = list(x.unique())
            return np.column_stack([x == level for level in self.levels]).astype(int)

    data = pd.DataFrame({"y": ["b", "a"]})
    response = design_matrices("Indicators(y) ~ 1", data).response
    fitted = response.component.callee

    result = response.evaluate_response(pd.DataFrame({"y": ["a"]}))

    np.testing.assert_array_equal(result, [[0, 1]])
    np.testing.assert_array_equal(response.design_matrix, [[1, 0], [0, 1]])
    assert response.component.callee is fitted
    assert fitted.levels == ["b", "a"]


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("y", [[0, 1, 0], [1, 0, 0]]),
        ("C(y)", [[0, 1, 0], [1, 0, 0]]),
        ("y['b']", [1, 0]),
    ],
)
def test_evaluate_categorical_response(formula, expected):
    """Reuse the fitted categorical or binary encoding and reject unknown levels."""
    data = pd.DataFrame({"y": ["c", "a", "b"]})
    response = design_matrices(f"{formula} ~ 1", data).response
    original = response.design_matrix.copy()
    levels = response.component.levels.copy()

    result = response.evaluate_response(pd.DataFrame({"y": ["b", "a"]}))

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(response.design_matrix, original)
    assert response.component.levels == levels
    with pytest.raises(ValueError, match="not present"):
        response.evaluate_response(pd.DataFrame({"y": ["d"]}))


def test_evaluate_binary_response_unseen(monkeypatch):
    """Encode unseen categories as zero under the silent policy."""
    monkeypatch.setattr(config, "EVAL_UNSEEN_CATEGORIES", "silent")
    data = pd.DataFrame({"y": ["a", "b"]})
    response = design_matrices("y['a'] ~ 1", data).response

    result = response.evaluate_response(pd.DataFrame({"y": ["a", "c"]}))

    np.testing.assert_array_equal(result, [1, 0])


def test_argument_data_names_preserve_fit():
    """Keep fitted column names as new columns take precedence over environment values."""
    data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
    response = design_matrices(
        "prop(y, n + extra) ~ 1", data, extra_namespace={"extra": 2}
    ).response
    component = response.component
    new = pd.DataFrame({"n": [7, 8]})

    trials = response.evaluate_new_data(new)
    overridden = response.evaluate_new_data(new.assign(extra=100))

    np.testing.assert_array_equal(trials, [9, 10])
    np.testing.assert_array_equal(overridden, [107, 108])
    assert component.get_argument("trials").var_names == {"n", "extra"}
    assert component.argument_data_names("trials") == {"n"}

    with pytest.raises(KeyError, match="n"):
        response.evaluate_new_data(new.drop(columns="n"))
    assert component.argument_data_names(1) == {"n"}


def test_proportion_invalid_trials_on_new_data():
    """Reject fractional trial counts from an expression on new data."""
    data = pd.DataFrame({"y": [1, 2], "n": [4, 6]})
    response = design_matrices("prop(y, n / 2) ~ 1", data).response

    with pytest.raises(ValueError, match="'trials' must be a collection of integer numbers"):
        response.evaluate_new_data(pd.DataFrame({"n": [5]}))


@pytest.mark.parametrize("argument", [1, "weights"])
def test_evaluate_positional_argument(argument):
    """Evaluate a positional argument by index or name with the original state and environment."""

    def weighted(y, weights):
        return y * weights

    data = pd.DataFrame({"y": [1, 2], "w": [2, 4]})
    response = design_matrices(
        "weighted(y, factor * center(w)) ~ 1", data, extra_namespace={"factor": 2}
    ).response
    component = response.term.term.components[0]

    result = component.evaluate_argument(argument, pd.DataFrame({"w": [4, 7, 9]}))

    np.testing.assert_array_equal(result, [2, 8, 12])


def test_evaluate_keyword_argument():
    """Evaluate a keyword argument without evaluating any of the response columns."""

    def counts(*columns, n):
        return np.column_stack((*columns, n))

    data = pd.DataFrame({"y1": [1, 2], "y2": [2, 1], "total": [3, 3]})
    response = design_matrices("counts(y1, y2, n=total + 1) ~ 1", data).response
    component = response.term.term.components[0]

    result = component.evaluate_argument("n", pd.DataFrame({"total": [7]}))

    np.testing.assert_array_equal(result, [8])


def test_evaluate_scalar_argument():
    """Select a scalar by position without inspecting the NumPy function's signature."""
    data = pd.DataFrame({"x": [1, 3]})
    response = design_matrices("np.maximum(x, 5 + 5) ~ 1", data).response
    component = response.term.term.components[0]

    result = component.evaluate_argument(1, pd.DataFrame(index=range(3)))

    assert result == 10


def test_evaluate_variadic_argument():
    """Require an individual position when a parameter collects multiple arguments."""

    def counts(*columns):
        return np.column_stack(columns)

    data = pd.DataFrame({"y1": [1, 2], "y2": [2, 1]})
    response = design_matrices("counts(y1, y2) ~ 1", data).response
    component = response.term.term.components[0]

    with pytest.raises(ValueError, match="Select a single argument"):
        component.evaluate_argument("columns", data)


def test_evaluate_stateful_call_argument():
    """Resolve the parameter of a fitted callable without applying its transformation."""
    data = pd.DataFrame({"x": [0, 4]})
    common = design_matrices("scale(center(x))", data).common
    component = common.terms["scale(center(x))"].components[0]

    result = component.evaluate_argument("x", pd.DataFrame({"x": [5, 8]}))

    np.testing.assert_array_equal(result, [3, 6])


def test_term_new_data_numeric():
    data = pd.DataFrame({"x": [10, 10, 10]})
    var_expr = Parser(Scanner("x").scan(False)).parse()
    var_term = Variable(var_expr.name.lexeme, var_expr.level)
    var_term.set_type(data)
    var_term.set_data()
    assert (var_term.value == [10, 10, 10]).all()
    data = pd.DataFrame({"x": [1, 2, 3]})
    assert (var_term.eval_new_data(data).T == [1, 2, 3]).all()


def test_call_new_data_numeric_stateful_transform():
    # The center() transformation remembers the value of the mean
    # of the first dataset passed, which is 10.
    env = Environment.capture(0)
    data = pd.DataFrame({"x": [10, 10, 10]})
    call_term = Call(LazyCall("center", [LazyVariable("x")], {}))
    call_term.set_type(data, env)
    call_term.set_data()
    assert (call_term.value == [0, 0, 0]).all()
    data = pd.DataFrame({"x": [1, 2, 3]})
    assert (call_term.eval_new_data(data) == [-9.0, -8.0, -7.0]).all()


def test_term_new_data_categoric():
    data = pd.DataFrame({"x": ["A", "B", "C"]})

    # Full rank encoding
    var_expr = Parser(Scanner("x").scan(False)).parse()
    var_term = Variable(var_expr.name.lexeme, var_expr.level)
    var_term.set_type(data)
    var_term.set_data(spans_intercept=True)
    assert (np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) == var_term.value).all()

    data = pd.DataFrame({"x": ["B", "C"]})
    assert (var_term.eval_new_data(data) == np.array([[0, 1, 0], [0, 0, 1]])).all()

    # It remembers it saw "A", "B", and "C", but not "D".
    # So when you pass a new level, it raises a ValueError.
    with pytest.raises(
        ValueError,
        match=re.escape("The levels (D) in 'x' are not present in the original data set."),
    ):
        data = pd.DataFrame({"x": ["B", "C", "D"]})
        var_term.eval_new_data(data)

    # The same with reduced encoding
    data = pd.DataFrame({"x": ["A", "B", "C"]})
    var_expr = Parser(Scanner("x").scan(False)).parse()
    var_term = Variable(var_expr.name.lexeme, var_expr.level)
    var_term.set_type(data)
    var_term.set_data()
    assert (np.array([[0, 0], [1, 0], [0, 1]]) == var_term.value).all()

    data = pd.DataFrame({"x": ["A", "C"]})
    assert (var_term.eval_new_data(data) == np.array([[0, 0], [0, 1]])).all()

    # It remembers it saw "A", "B", and "C", but not "D".
    # So when you pass a new level, it raises a ValueError.
    with pytest.raises(
        ValueError,
        match=re.escape("The levels (D) in 'x' are not present in the original data set."),
    ):
        data = pd.DataFrame({"x": ["B", "C", "D"]})
        var_term.eval_new_data(data)


def test_call_new_data_categoric_stateful_transform():
    env = Environment.capture(0)
    data = pd.DataFrame({"x": [1, 2, 3]})

    # Full rank encoding
    call_term = Call(LazyCall("C", [LazyVariable("x")], {}))
    call_term.set_type(data, env)
    call_term.set_data(spans_intercept=True)
    assert (np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) == call_term.value).all()

    data = pd.DataFrame({"x": [2, 3]})
    assert (call_term.eval_new_data(data) == np.array([[0, 1, 0], [0, 0, 1]])).all()

    with pytest.raises(
        ValueError,
        match=re.escape("The levels (4) in 'C(x)' are not present in the original data set"),
    ):
        data = pd.DataFrame({"x": [2, 3, 4]})
        call_term.eval_new_data(data)

    # The same with reduced encoding
    data = pd.DataFrame({"x": [1, 2, 3]})
    call_term = Call(LazyCall("C", [LazyVariable("x")], {}))
    call_term.set_type(data, env)
    call_term.set_data()
    assert (np.array([[0, 0], [1, 0], [0, 1]]) == call_term.value).all()

    data = pd.DataFrame({"x": [1, 3]})
    assert (call_term.eval_new_data(data) == np.array([[0, 0], [0, 1]])).all()

    # It remembers it saw "A", "B", and "C", but not "D".
    # So when you pass a new level, it raises a ValueError.
    with pytest.raises(
        ValueError,
        match=re.escape("The levels (4) in 'C(x)' are not present in the original data set"),
    ):
        data = pd.DataFrame({"x": [2, 3, 4]})
        call_term.eval_new_data(data)


def test_model_numeric_common(data, data2):
    dm = design_matrices("y ~ np.exp(x) + z", data)
    common2 = dm.common.evaluate_new_data(data2)
    assert np.allclose(np.exp(data2["x"]), common2["np.exp(x)"].flatten())
    assert np.allclose(data2["z"], common2["z"].flatten())

    dm = design_matrices("y ~ center(x) + scale(z)", data)
    common1 = dm.common
    common2 = dm.common.evaluate_new_data(data2)

    # First, assert stateful transforms remember the original parameter values
    t1_mean1 = common1.terms["center(x)"].components[0].call.stateful_transform.mean
    t1_mean2 = common2.terms["center(x)"].components[0].call.stateful_transform.mean
    assert np.allclose(t1_mean1, 0, atol=1)
    assert np.allclose(t1_mean1, t1_mean2)

    t2_mean1 = common1.terms["scale(z)"].components[0].call.stateful_transform.mean
    t2_mean2 = common2.terms["scale(z)"].components[0].call.stateful_transform.mean
    t2_std1 = common1.terms["scale(z)"].components[0].call.stateful_transform.std
    t2_std2 = common2.terms["scale(z)"].components[0].call.stateful_transform.std
    assert np.allclose(t2_mean1, 0, atol=1)
    assert np.allclose(t2_std1, 1, atol=1)
    assert np.allclose(t2_mean1, t2_mean2)
    assert np.allclose(t2_std1, t2_std2)

    # Second, assert variables have been transformed using original parameter values
    assert np.allclose(common2["center(x)"].flatten(), data2["x"] - t1_mean1)
    assert np.allclose(common2["scale(z)"].flatten(), (data2["z"] - t2_mean1) / t2_std1)


def test_model_categoric_common(data, data2):
    dm = design_matrices("y ~ g1", data)
    common1 = dm.common
    common2 = common1.evaluate_new_data(data2)
    arr = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])

    assert common1.terms["g1"] == common2.terms["g1"]
    assert np.allclose(common2["g1"].flatten(), arr)

    dm = design_matrices("y ~ 0 + C(u)", data)
    common1 = dm.common
    common2 = common1.evaluate_new_data(data2)
    arr = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, 1],
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
        ]
    )
    assert common1.terms["C(u)"] == common2.terms["C(u)"]
    assert (common2["C(u)"] == arr).all()


def test_model_numeric_group(data, data2):
    dm = design_matrices("y ~ (x|g1)", data)
    group1 = dm.group
    group2 = group1.evaluate_new_data(data2)

    # These even share their ID..
    # NOTE: Terms are the same, but the design matrices change because they're based on != data
    assert group1.terms["1|g1"] == group2.terms["1|g1"]
    assert group1.terms["x|g1"] == group2.terms["x|g1"]

    #


def test_model_categoric_group(data, data2):
    dm = design_matrices("y ~ (0 + g1|g2)", data)
    group1 = dm.group
    group2 = group1.evaluate_new_data(data2)

    assert group1.terms["g1|g2"] == group2.terms["g1|g2"]

    arr = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
        ]
    )
    assert (group2["g1|g2"] == arr).all()


def test_nested_transform(data, data2):
    # Nested transformation still remembers original parameters
    common = design_matrices("I(center(x) ** 2)", data).common

    x = common.evaluate_new_data(data2)["I(center(x) ** 2)"]
    y = (data2["x"] - data["x"].mean()) ** 2

    assert np.allclose(x.flatten(), np.array(y).flatten())

    # A more complicated example involving a stateful transform, with an external function call
    # with a binary operator
    common = design_matrices("scale(np.exp(x) + 1)", data).common

    x = common.evaluate_new_data(data2)["scale(np.exp(x) + 1)"]
    y = (np.exp(data2["x"]) + 1 - np.mean(np.exp(data["x"]) + 1)) / np.std(np.exp(data["x"]) + 1)
    assert np.allclose(x.flatten(), np.array(y).flatten())


def test_components_arent_shared():
    """
    Components used in full interaction operator used to be shared between terms, which may save
    space and time, but result in unexpected behavior if components have different encodings
    in the different terms.
    """
    data = pd.DataFrame(
        {
            "y": np.random.normal(size=100),
            "x": np.random.normal(size=100),
            "g": np.random.choice(["A", "B", "C"], size=100),
        }
    )

    common = design_matrices("y ~ 0 + x*g", data).common
    assert id(common.terms["x"].components[0]) != id(common.terms["x:g"].components[0])
    assert id(common.terms["g"].components[0]) != id(common.terms["x:g"].components[1])

    new_data = data = pd.DataFrame(
        {
            "y": np.random.normal(size=100),
            "x": np.random.normal(size=100),
            "g": np.random.choice(["A", "B", "C"], size=100),
        }
    )

    new_common = common.evaluate_new_data(new_data)
    assert new_common.design_matrix.shape[1] == 6


def test_eval_new_data_when_evaluated_false(data, data2):
    dm = design_matrices("y ~ x + (g1|g2)", data)
    common = dm.common
    group = dm.group

    common.evaluated = False
    group.evaluated = False

    with pytest.raises(ValueError):
        common.evaluate_new_data(data2)
    with pytest.raises(ValueError):
        group.evaluate_new_data(data2)


@pytest.mark.parametrize("predictor", ["g", "C(g)"])
def test_eval_unseen_categories(predictor):
    """Apply the unseen-level policy to both variables and categorical calls."""
    df = pd.DataFrame({"x": np.arange(10), "g": list("abcde") * 2})
    df2 = pd.DataFrame({"g": list("abxz")})
    dm = design_matrices(f"x ~ 0 + {predictor}", df)

    with pytest.raises(ValueError, match="not present in the original data set"):
        dm.common.evaluate_new_data(df2)

    config.EVAL_UNSEEN_CATEGORIES = "warning"
    with pytest.warns(UserWarning, match="It's impossible to select appropriate contrasts"):
        common2 = dm.common.evaluate_new_data(df2)
        assert np.array_equal(
            common2.design_matrix,
            np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
        )

    config.EVAL_UNSEEN_CATEGORIES = "silent"
    common2 = dm.common.evaluate_new_data(df2)
    assert np.array_equal(
        common2.design_matrix,
        np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
    )

    # Reset config
    config.EVAL_UNSEEN_CATEGORIES = "error"


def test_new_group_specific_groups():
    config.EVAL_UNSEEN_CATEGORIES = "silent"
    df = pd.DataFrame(
        {"x": [1, 2, 3, 4], "g1": ["G1", "G1", "G2", "G2"], "g2": ["G3", "G4", "G3", "G4"]}
    )

    df_2 = pd.DataFrame({"x": [5, 6], "g1": ["NEW_1", "NEW_2"], "g2": ["G3", "NEW_4"]})
    df_3 = pd.DataFrame({"x": [7, 8], "g1": ["G1", "G2"], "g2": ["NEW_3", "NEW_4"]})

    # Simple group, intercept, and numeric predictor
    group = design_matrices("1 + (1 + x | g1)", df).group
    group_new = group.evaluate_new_data(df_2)
    assert group_new.factors_with_new_levels == ("g1",)
    assert np.array_equal(np.array(group_new), np.array([[0, 0, 1, 0, 0, 5], [0, 0, 1, 0, 0, 6]]))

    # Simple group, intecept, and numeric predictor. Two groups.
    group = design_matrices("1 + (1 + x | g1) + (1 + x | g2)", df).group

    group_new = group.evaluate_new_data(df_2)
    assert group_new.factors_with_new_levels == ("g1", "g2")
    assert np.array_equal(
        np.array(group_new),
        np.array([[0, 0, 1, 0, 0, 5, 1, 0, 0, 5, 0, 0], [0, 0, 1, 0, 0, 6, 0, 0, 1, 0, 0, 6]]),
    )

    group_new = group.evaluate_new_data(df_3)
    assert group_new.factors_with_new_levels == ("g2",)
    assert np.array_equal(
        np.array(group_new),
        np.array([[1, 0, 7, 0, 0, 0, 1, 0, 0, 7], [0, 1, 0, 8, 0, 0, 1, 0, 0, 8]]),
    )

    # Simple group, categoric predictor
    group = design_matrices("1 + (0 + g1 | g2)", df).group
    group_new = group.evaluate_new_data(df_3)

    assert group_new.factors_with_new_levels == ("g2",)
    assert np.array_equal(
        np.array(group_new),
        np.array([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]),
    )

    # Composite group, numeric predictor
    group = design_matrices("1 + (1 + x | g1:g2)", df).group
    group_new = group.evaluate_new_data(df_2)

    assert group_new.factors_with_new_levels == ("g1:g2",)
    assert np.array_equal(
        np.array(group_new),
        np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0, 5], [0, 0, 0, 0, 1, 0, 0, 0, 0, 6]]),
    )

    group_new = group.evaluate_new_data(df_3)
    assert group_new.factors_with_new_levels == ("g1:g2",)
    assert np.array_equal(
        np.array(group_new),
        np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0, 7], [0, 0, 0, 0, 1, 0, 0, 0, 0, 8]]),
    )

    # Reset config
    config.EVAL_UNSEEN_CATEGORIES = "error"


def test_group_factor_evaluates_new_data_indices():
    train = pd.DataFrame({"y": [0, 1, 2, 3], "g": ["a", "a", "b", "b"]})
    term = design_matrices("y ~ (1 | g)", train).group.terms["1|g"]
    new_data = pd.DataFrame({"g": ["b", None, "new-1", "new-2", "new-1", "a", np.nan]})

    index, new_groups = term.eval_new_data_group_index(new_data)

    assert index.dtype == np.int64
    assert np.array_equal(index, np.array([1, -1, 2, 3, 2, 0, -1], dtype=np.int64))
    assert new_groups == ("new-1", "new-2")


def test_group_interaction_evaluates_new_data_indices_in_factor_column_order():
    # The fitted data only contains the diagonal combinations.
    # Formulae nevertheless creates a full Cartesian product of factor columns.
    train = pd.DataFrame({"y": [0, 1], "left": ["a", "b"], "right": ["x", "y"]})
    term = design_matrices("y ~ (1 | left:right)", train).group.terms["1|left:right"]
    new_data = pd.DataFrame(
        {
            "left": ["a", "b", "new", "new", "new", "a", None],
            "right": ["y", "x", "x", "x", "y", None, "new"],
        }
    )

    index, new_groups = term.eval_new_data_group_index(new_data)

    assert term.factor.data.shape[1] == 4
    assert np.array_equal(index, np.array([1, 2, 4, 4, 5, -1, -1], dtype=np.int64))
    assert new_groups == (("new", "x"), ("new", "y"))


def test_group_factor_call_evaluates_new_data_indices():
    train = pd.DataFrame({"y": [0, 1], "g": ["a", "b"]})
    term = design_matrices("y ~ (1 | C(g))", train).group.terms["1|C(g)"]

    index, new_groups = term.eval_new_data_group_index(pd.DataFrame({"g": ["b", "new", None]}))

    assert np.array_equal(index, np.array([1, 2, -1], dtype=np.int64))
    assert new_groups == ("new",)


@pytest.fixture
def sensor_design():
    data = pd.DataFrame({"x": [10, 20], "z": [2, 3], "g": ["a", "b"]})
    columns = ["z", "x"]
    design = design_matrices("sensors + (sensors | g)", data, terms={"sensors": columns})
    columns.reverse()
    return design


def test_matrix_term_new_data(sensor_design):
    """Reuse the fitted column order on repeated predictions in the input row order."""
    common = sensor_design.common
    new = pd.DataFrame({"x": [80, 90], "extra": [0, 0], "z": [11, 13]}, index=[5, 2])

    first = common.evaluate_new_data(new)
    second = common.evaluate_new_data(new.iloc[::-1])

    assert first.terms["sensors"].labels == ["z", "x"]
    np.testing.assert_array_equal(first["sensors"], [[11, 80], [13, 90]])
    np.testing.assert_array_equal(second["sensors"], [[13, 90], [11, 80]])
    np.testing.assert_array_equal(common["sensors"], [[2, 10], [3, 20]])


def test_matrix_term_new_interaction(data):
    """Reuse the fitted reference level when new data contains only the other level."""
    common = design_matrices("g2 * sensors", data, terms={"sensors": ["z", "x"]}).common
    new = pd.DataFrame({"x": [80], "z": [11], "g2": ["b"]})

    pred = common.evaluate_new_data(new)

    np.testing.assert_array_equal(pred["g2:sensors"], [[11, 80]])


def test_matrix_term_new_group_data(sensor_design):
    """Preserve fitted group and slope order when the new rows start with another group."""
    new = pd.DataFrame({"x": [80, 90], "z": [11, 13], "g": ["b", "a"]})

    group = sensor_design.group.evaluate_new_data(new)

    assert group.slices["sensors|g"] == slice(2, 6)
    np.testing.assert_array_equal(group["sensors|g"].toarray(), [[0, 0, 11, 80], [13, 90, 0, 0]])


def test_matrix_term_unseen_group(sensor_design, monkeypatch):
    """The unseen group policy applies to all slopes of a matrix term together."""
    new = pd.DataFrame({"x": [80], "z": [11], "g": ["c"]})

    with pytest.raises(ValueError, match="not present"):
        sensor_design.group.evaluate_new_data(new)

    monkeypatch.setattr(config, "EVAL_UNSEEN_CATEGORIES", "silent")
    group = sensor_design.group.evaluate_new_data(new)

    assert group.factors_with_new_levels == ("g",)
    assert "__NEW_FACTOR_GROUP__" in str(group)
    np.testing.assert_array_equal(group["sensors|g"].toarray(), [[0, 0, 0, 0, 11, 80]])


@pytest.mark.parametrize("level, expected_factors", [("c", ("g",)), ("a", ())])
def test_chained_group_predictions(sensor_design, monkeypatch, level, expected_factors):
    """Chained predictions identify unseen groups relative to the original fit."""
    monkeypatch.setattr(config, "EVAL_UNSEEN_CATEGORIES", "silent")
    fitted = sensor_design.group
    unseen = pd.DataFrame({"x": [80], "z": [11], "g": ["c"]})
    new = pd.DataFrame({"x": [90], "z": [13], "g": [level]})

    direct = fitted.evaluate_new_data(new)
    chained = fitted.evaluate_new_data(unseen).evaluate_new_data(new)

    assert chained.factors_with_new_levels == expected_factors
    assert chained.slices == direct.slices
    assert str(chained) == str(direct)
    np.testing.assert_array_equal(chained.design_matrix.toarray(), direct.design_matrix.toarray())


@pytest.mark.parametrize(
    "data, message",
    [
        (pd.DataFrame({"x": [1]}), "Missing.*sensors.*z"),
        (pd.DataFrame([[1, 2, 3]], columns=["x", "z", "z"]), "Duplicate.*sensors.*z"),
        (pd.DataFrame({"x": [1], "z": ["2"]}), "sensors.*real numeric.*z"),
        (pd.DataFrame({"x": [1], "z": [2j]}), "sensors.*real numeric.*z"),
    ],
)
def test_matrix_term_invalid_data(sensor_design, data, message):
    """Report the same source column error at fit time and on new observations."""
    with pytest.raises(ValueError, match=message):
        design_matrices("sensors", data, terms={"sensors": ["z", "x"]})

    with pytest.raises(ValueError, match=message):
        sensor_design.common.evaluate_new_data(data)


def test_matrix_term_missing_group_column(sensor_design):
    """A column named after the term cannot replace a missing source for a group slope."""
    new = pd.DataFrame({"g": ["a"], "sensors": [0], "x": [80]})

    with pytest.raises(ValueError, match="Missing.*sensors.*z"):
        sensor_design.group.evaluate_new_data(new)
