import inspect
import sys
import warnings

import numpy as np
import pandas as pd

from pandas.api.types import is_numeric_dtype, is_string_dtype

from formulae.categorical import ENCODINGS, CategoricalBox, Treatment
from formulae.config import config
from formulae.environment import Environment
from formulae.terms.call_resolver import get_function_from_module
from formulae.transforms import TRANSFORMS, Proportion, Offset
from formulae.utils import is_categorical_dtype


class Call:  # pylint: disable=too-many-instance-attributes
    """Call in a model term.

    This class and [Variable](`formulae.terms.Variable`) are the atomic components of a model term.

    This object supports stateful transformations defined in `formulae.transforms`.
    A transformation of this type defines its parameters the first time it is called,
    and then can be used to recompute the transformation with memorized parameter values.
    This behavior is useful when implementing a predict method and using transformations such
    as `center(x)` or `scale(x)`. `center(x)` memorizes the value of the mean, and
    `scale(x)` memorizes both the mean and the standard deviation.

    Parameters
    ----------
    call : formulae.terms.call_resolver.LazyCall
        The call expression returned by the parser.
    is_response : bool
        Indicates whether this call represents a response. Defaults to `False`.
    name : str, optional
        The original spelling of the call in the formula, used for its label.
    """

    def __init__(self, call, is_response=False, *, name=None):
        self.call = call
        self.is_response = is_response
        self.name = str(self.call) if name is None else name
        self.contrast_matrix = None
        self.env = None
        self.kind = None
        self.levels = None
        self.spans_intercept = None
        self.value = None
        self._intermediate_data = None
        self._data_names = None

    def __hash__(self):
        return hash(self.call)

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        return self.call == other.call

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"{self.__class__.__name__}({self.name})"

    def accept(self, visitor):
        """Accept method called by a visitor.

        Visitors are those available in call_utils.py, and are used to work with call terms.
        """
        return visitor.visitCallTerm(self)

    @property
    def callee(self):
        """Return the resolved function or the fitted transformation instance.

        Use this object to read function metadata or learned parameters.
        `call.callee` on the underlying expression holds the function name,
        while `kind` describes the result of the call.

        Examples
        --------
        >>> from formulae import design_matrices
        >>> data = pd.DataFrame({"x": [2, 4]})
        >>> common = design_matrices("center(x)", data).common
        >>> component = common.terms["center(x)"].components[0]
        >>> float(component.callee.mean)
        3.0
        """
        if self.call.stateful_transform is not None:
            return self.call.stateful_transform
        return get_function_from_module(self.call.callee, self.env)

    @property
    def var_names(self):
        """Return the set of variable names referenced by the call.

        Each argument also exposes `var_names`. Names are resolved against the data
        first and then the evaluation environment. Use `argument_data_names()`
        to identify the columns used when fitting an argument.
        """
        return self.call.var_names

    def set_type(self, data_mask, env):
        """Evaluates function and determines the type of the result of the call.

        Evaluates the function call and sets the `.kind` property to `"numeric"` or
        `"categoric"` depending on the type of the result. It also stores the intermediate result
        of the evaluation in `._intermediate_data` to prevent us from computing the same thing
        more than once.

        Parameters
        ----------
        data_mask : pd.DataFrame
            The data frame where variables are taken from
        env : Environment
            The environment where values and functions are taken from.
        """
        # We initialize an environment where transformations and encodings are available first
        # This makes sure formulae uses the internal objects instead of objects that may be
        # available in the namespace where 'design_matrices' is called.
        transforms_env = Environment([{**TRANSFORMS, **ENCODINGS}])
        self.env = transforms_env.with_outer_namespace(env.namespace)
        x = self.call.eval(data_mask, self.env)

        if is_numeric_dtype(x):
            self.kind = "numeric"
        elif is_string_dtype(x) or is_categorical_dtype(x) or isinstance(x, CategoricalBox):
            self.kind = "categoric"
        elif isinstance(x, Offset):
            self.kind = "offset"
            x.set_size(len(data_mask.index))
        elif isinstance(x, Proportion):
            self.kind = "proportion"
        else:
            raise ValueError(f"Call result is of an unrecognized type ({type(x)}).")
        self._intermediate_data = x
        self._data_names = self.var_names.intersection(data_mask)

    def set_data(self, spans_intercept=False):
        """Finishes the evaluation of the call according to its type.

        It does not support multi-level categoric responses yet.
        If `self.is_response` is `True` and the variable is of a categoric type, this method
        returns a 1d array of 0-1 instead of a matrix.
        # XTODO: Fix previous point
        In practice, it just completes the evaluation that started with `self.set_type()`.

        Parameters
        ----------
        spans_intercept : bool
            Indicates if the encoding of categorical variables spans the intercept or not.
            Omitted when the variable is numeric.
        """
        try:
            if self.kind is None:
                raise ValueError("Call result type is not set.")
            if self.kind == "numeric":
                self.eval_numeric(self._intermediate_data)
            elif self.kind == "categoric":
                if isinstance(self._intermediate_data, CategoricalBox):
                    self.eval_categorical_box(self._intermediate_data, spans_intercept)
                else:
                    self.eval_categoric(self._intermediate_data, spans_intercept)
            elif self.kind == "offset":
                self.eval_offset(self._intermediate_data)
            elif self.kind == "proportion":
                self.eval_proportion(self._intermediate_data)
            else:
                raise ValueError(f"Call result is of an unrecognized type ({self.kind}).")
        except:
            print("Unexpected error while trying to evaluate a Call:", sys.exc_info()[0])
            raise

    def eval_numeric(self, x):
        """Finishes evaluation of a numeric call.

        Converts the intermediate values of the call into a numpy array of shape `(n, 1)`,
        where `n` is the number of observations. This method is used both in `self.set_data`
        and in `self.eval_new_data`.

        Parameters
        ----------
        x : np.ndarray or pd.Series
            The intermediate values resulting from the call.

        Returns
        -------
        result : dict
            A dictionary with keys `"value"` and `"kind"`. The first contains the result of the
            evaluation, and the latter is equal to `"numeric"`.
        """
        if isinstance(x, np.ndarray):
            self.value = x
        elif isinstance(x, pd.Series):
            self.value = x.values
        else:
            raise ValueError(f"Call result is of an unrecognized type ({type(x)}).")

    def eval_categoric(self, x, spans_intercept):
        """Finishes evaluation of categoric call.

        First, it checks whether the intermediate evaluation returned is ordered. If not, it
        creates a category where the levels are the observed in the variable. They are sorted
        according to `sorted()` rules.

        Then, it determines the reference level as well as all the other levels. If the variable
        is a response, the value returned is a dummy with 1s for the reference level and 0s
        elsewhere. If it is not a response variable, it determines the matrix of dummies according
        to the levels and the encoding passed.

        Parameters
        ----------
        x : np.ndarray or pd.Series
            The intermediate values of the variable.
        spans_intercept : bool
            Indicates if the encoding of categorical variables spans the intercept or not.
            Omitted when the variable is numeric.
        """

        # If not ordered, we make it ordered.
        if not hasattr(x.dtype, "ordered") or not x.dtype.ordered:
            categories = sorted(np.unique(x).tolist())
            dtype = pd.api.types.CategoricalDtype(categories=categories, ordered=True)
            x = pd.Categorical(x).astype(dtype)
        else:
            x = pd.Categorical(x)

        self.levels = x.categories.tolist()

        treatment = Treatment()
        if spans_intercept:
            self.contrast_matrix = treatment.code_with_intercept(self.levels)
        else:
            self.contrast_matrix = treatment.code_without_intercept(self.levels)

        self.value = self.contrast_matrix.matrix[x.codes]
        self.spans_intercept = spans_intercept

    def eval_categorical_box(self, box, spans_intercept):
        data = box.data
        levels = box.levels
        contrast = box.contrast

        if contrast is None:
            contrast = Treatment()

        if levels is None:
            categories = sorted(list(set(data)))
        else:
            categories = levels

        dtype = pd.api.types.CategoricalDtype(categories=categories, ordered=True)
        data = pd.Categorical(data).astype(dtype)
        self.levels = categories

        if spans_intercept:
            self.contrast_matrix = contrast.code_with_intercept(categories)
        else:
            self.contrast_matrix = contrast.code_without_intercept(categories)

        self.value = self.contrast_matrix.matrix[data.codes]
        self.spans_intercept = spans_intercept

    def eval_proportion(self, proportion):
        if not self.is_response:
            raise ValueError("'proportion()' can only be used as a response term.")
        self.value = proportion.eval()

    def eval_offset(self, offset):
        if self.is_response:
            raise ValueError("offset() cannot be used as a response term.")
        self.value = offset.eval()

    def get_argument(self, argument):
        """Return the original argument expression without evaluating it.

        Parameters
        ----------
        argument : int or str
            Zero-based index among positional arguments or an explicit keyword.
            A positional argument can also be selected by parameter name when
            the fitted callable exposes a Python signature.

        Returns
        -------
        expression
            The expression used by `evaluate_argument()`, including the fitted
            state of any nested transformations. To enumerate positional expressions
            in order, including duplicates, iterate over `component.call.args`.
            Use `variable_name` for a direct name (including a quoted name) and
            `var_names` for all referenced names. For example, `n + 2` references
            `n` but has `variable_name=None`. The `is_literal` flag includes
            `None` and signed numbers like `-5`. Calls and binary expressions
            such as `5 + 5` are never literals.

        Raises
        ------
        IndexError
            The positional index is out of range.
        KeyError
            The name is absent from the bound arguments. Python defaults are
            omitted, while an explicit `None` has its own expression.
        ValueError
            The name selects a group of variadic arguments. Select each by
            position or keyword instead.

        Examples
        --------
        >>> from formulae import design_matrices
        >>> data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
        >>> response = design_matrices("prop(y, n + 2) ~ 1", data).response
        >>> component = response.component
        >>> component.get_argument("trials") is component.get_argument(1)
        True
        >>> component.get_argument("trials").var_names
        {'n'}
        """
        if isinstance(argument, int):
            return self.call.args[argument]
        if argument in self.call.kwargs:
            return self.call.kwargs[argument]

        bound = inspect.signature(self.callee).bind(*self.call.args, **self.call.kwargs)
        expression = bound.arguments[argument]
        if isinstance(expression, (tuple, dict)):
            raise ValueError("Select a single argument by position or keyword.")
        return expression

    def argument_data_names(self, argument):
        """Return the data columns used to fit one argument.

        Parameters
        ----------
        argument : int or str
            Position or name passed to `get_argument()`.

        Returns
        -------
        set of str
            Names supplied by the original data. During evaluation, new columns
            still take precedence over names in the environment.

        Examples
        --------
        >>> from formulae import design_matrices
        >>> data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
        >>> response = design_matrices(
        ...     "prop(y, n + extra) ~ 1", data, extra_namespace={"extra": 2}
        ... ).response
        >>> component = response.component
        >>> sorted(component.get_argument("trials").var_names)
        ['extra', 'n']
        >>> component.argument_data_names("trials")
        {'n'}
        """
        if self._data_names is None:
            raise ValueError("Fit the call before inspecting its data columns.")
        return self.get_argument(argument).var_names.intersection(self._data_names)

    def evaluate_argument(self, argument, data):
        """Evaluate one argument of a fitted call on new data.

        The expression selected by `get_argument()` uses the original environment
        and any state learned by nested transformations. The other arguments and the outer function
        are skipped.

        Parameters
        ----------
        argument : int or str
            Zero-based positional index or keyword supplied in the formula.
            A positional argument can also be selected by parameter name when
            the callable exposes a Python signature.
        data : pd.DataFrame
            New observations for the selected argument.

        Returns
        -------
        object
            The expression's value. A scalar remains a scalar.

        Examples
        --------
        >>> from formulae import design_matrices
        >>> data = pd.DataFrame({"y": [1, 2], "n": [3, 4]})
        >>> response = design_matrices("prop(y, n + 2) ~ 1", data).response
        >>> component = response.component
        >>> component.evaluate_argument("trials", pd.DataFrame({"n": [5, 6]})).tolist()
        [7, 8]
        """
        expression = self.get_argument(argument)
        return expression.eval(data, self.env)

    def eval_new_data(self, data_mask):
        """Evaluates the function call with new data.

        This method evaluates the function call within a new data mask. If the transformation
        applied is a stateful transformation, it uses the proper object that remembers all
        parameters or settings that may have been set in a first pass.

        Parameters
        ----------
        data_mask : pd.DataFrame
            The data frame where variables are taken from

        Returns
        -------
        result : np.array
            The rules for the shape of this array are the rules for `self.eval_numeric()` and
            `self.eval_categoric()`. The first applies for numeric calls, the second for
            categoric ones.
        """
        if self.kind in ["numeric", "categoric"]:
            x = self.call.eval(data_mask, self.env)
            if self.kind == "numeric":
                result = self.eval_new_data_numeric(x)
            elif isinstance(x, CategoricalBox):
                result = self.eval_new_data_categorical_box(x)
            else:
                result = self.eval_new_data_categoric(x)
        elif self.kind == "offset":
            result = self.eval_new_data_offset(data_mask)
        elif self.kind == "proportion":
            result = self.eval_new_data_proportion(data_mask)
        else:
            raise ValueError(f"Call result is of an unrecognized type ({self.kind}).")

        return result

    def eval_new_data_numeric(self, x):
        return np.asarray(x)

    def eval_new_data_categoric(self, x):
        """Evaluates the call with new data when the result of the call is categoric.

        This method also checks the levels observed in the new data frame are included within the
        set of the levels of the result of the original call If not, an error is raised.

        x : np.ndarray or pd.Series
            The intermediate values of the variable.

        Returns
        -------
        result : np.array
            Numeric numpy array `(n, p)`, where `n` is the number of observations and `p` the
            number of dummy variables used in the numeric representation of the categorical
            variable.
        """
        new_data_levels = set(x)
        original_levels = set(self.levels)
        difference = new_data_levels - original_levels

        if not difference:
            idxs = pd.Index(self.levels).get_indexer(x)
            return self.contrast_matrix.matrix[idxs]

        if config["EVAL_UNSEEN_CATEGORIES"] == "error":
            difference = [str(x) for x in difference]
            raise ValueError(
                f"The levels ({', '.join(difference)}) in '{self.name}' are not present in the "
                "original data set."
            )
        # When there's an unseen category it will first use it as if it was the first category
        # so we can still index 'contrast_matrix.matrix' but then it will replace all the values
        # in there with all zeros.

        # pandas uses '-1' for unseen levels
        idxs_original = pd.Index(self.levels).get_indexer(x)
        idxs_modified = np.copy(idxs_original)
        idxs_modified[idxs_original == -1] = 0
        contribution = self.contrast_matrix.matrix[idxs_modified]
        contribution[idxs_original == -1] = 0

        if config["EVAL_UNSEEN_CATEGORIES"] == "warning":
            difference = [str(x) for x in difference]
            warnings.warn(
                f"The levels ({', '.join(difference)}) in '{self.name}' are not present in the "
                "original data set. It's impossible to select appropriate contrasts for them. "
                "Setting all the indicator variables to zero."
            )
        return contribution

    def eval_new_data_categorical_box(self, x):
        return self.eval_new_data_categoric(x.data)

    def eval_new_data_offset(self, data_mask):
        if self._intermediate_data.kind == "constant":
            # Return value passed as the argument
            result = np.ones(len(data_mask.index)) * self.call.args[0].value
        else:
            # This works both for LazyVariable (offset(x)) and LazyCall (offset(np.log(x)))
            offset = self.call.eval(data_mask, self.env)  # returns instance of Offset
            values = offset.eval()
            if isinstance(values, pd.Series):
                values = values.to_numpy()
            result = values
        return result

    def eval_new_data_proportion(self, data_mask):
        values = self.evaluate_argument("trials", data_mask)
        return Proportion.validate_trials(values, len(data_mask))

    @property
    def labels(self):
        """Obtain labels of the columns in the design matrix associated with this Call"""
        labels = None
        if self.kind in ["numeric", "offset"]:
            if self.value.ndim == 2 and self.value.shape[1] > 1:
                labels = [f"{self.name}[{i}]" for i in range(self.value.shape[1])]
            else:
                labels = [self.name]
        elif self.kind == "categoric":
            labels = [f"{self.name}[{label}]" for label in self.contrast_matrix.labels]

        return labels
