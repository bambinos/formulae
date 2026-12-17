# pylint: disable=relative-beyond-top-level
import logging
import textwrap

import numpy as np
import pandas as pd
from scipy import sparse

from .environment import Environment
from .model_description import model_description
from .terms import Term
from .terms.variable import MatrixVariable
from .utils import flatten_list

_log = logging.getLogger("formulae")


def _as_array(matrix, dtype, copy):
    if copy is None:
        return np.asarray(matrix, dtype=dtype)
    return np.array(matrix, dtype=dtype, copy=copy)


class DesignMatrices:
    """A wrapper of the response, the common, and group specific effects.

    Parameters
    ----------
    model : Model
        The model description, the result of calling `model_description`.
    data : pandas.DataFrame
        The data frame where variables are taken from.
    env : Environment
        The environment where values and functions are taken from.

    Attributes
    ----------
    response : ResponseMatrix
        The response in the model. Access its values with `self.response.design_matrix`. It is
        `None` if there is no response term in the model.
    common : CommonEffectsMatrix
        The common effects (a.k.a. fixed effects) in the model. The design matrix can be accessed
        with `self.common.design_matrix`. The submatrix for a term is accessed via
        `self.common[term_name]`. It is `None` if there are no common terms in the
        model.
    group : GroupEffectsMatrix
        The group specific effects (a.k.a. random effects) in the model. The design matrix can be
        accessed with `self.group.design_matrix`. The submatrix for a term is accessed via
        `self.group[term_name]`. It is `None` if there are no group specific terms in the
        model.
    """

    def __init__(self, model, data, env):
        self.data = data
        self.env = env
        self.response = None
        self.common = None
        self.group = None
        self.model = model

        # Evaluate terms in the model
        self.model.eval(data, env)

        if self.model.response:
            self.response = ResponseMatrix(self.model.response)
            self.response.evaluate(data, env)

        if self.model.common_terms:
            self.common = CommonEffectsMatrix(self.model.common_terms)
            self.common.evaluate(data, env)

        if self.model.group_terms:
            self.group = GroupEffectsMatrix(self.model.group_terms)
            self.group.evaluate(data, env)

    def __getitem__(self, index):
        return (self.response, self.common, self.group)[index]

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        entries = []
        if self.response:
            entries += [glue_and_align("Response: ", self.response.design_matrix.shape, 30)]

        if self.common:
            entries += [glue_and_align("Common: ", self.common.design_matrix.shape, 30)]

        if self.group:
            entries += [glue_and_align("Group-specific: ", self.group.design_matrix.shape, 30)]

        msg = (
            "DesignMatrices\n\n"
            + glue_and_align("", "(rows, cols)", 30)
            + "\n"
            + "\n".join(entries)
            + "\n\n"
            + "Use .response, .common, or .group to access the different members."
        )
        return msg


class ResponseMatrix:
    """Response matrix for a model.

    Parameters
    ----------
    term : Response
        The term that represents the response in the model.

    Attributes
    ----------
    design_matrix : np.array
        The fitted response values as a vector or matrix.
    name : str
        The name of the response term.
    kind : str
        The kind of the response. Can be `"numeric"`, `"categoric"` or `"proportion"`.
    """

    def __init__(self, term):
        self.term = term
        self.name = self.term.term.name
        self.data = None
        self.design_matrix = None
        self.env = None
        self.kind = None
        self.levels = None  # Not None for categorical variables

    @property
    def component(self):
        """Return the single variable or call that defines the response.

        A simple name such as `y` yields a `Variable`. A function such as
        `prop(y, n)` yields a `Call`, even when its result has multiple columns.
        Formulae rejects response terms with multiple components.
        """
        (component,) = self.term.term.components
        return component

    def evaluate(self, data, env):
        """Evaluates `self.term` inside the data mask provided by `data` and
        updates `self.design_matrix` and `self.name`.

        Parameters
        ----------
        data : pandas.DataFrame
            The data frame where variables are taken from.
        env : Environment
            The environment where values and functions are taken from.

        """
        self.data = data
        self.env = env
        self.term.set_type(self.data, self.env)
        self.term.set_data()
        self.kind = self.term.term.kind
        self.design_matrix = self.term.term.data
        self.levels = self.term.term.levels

    def evaluate_response(self, data):
        """Evaluate the complete response using the fitted transformations and encoding.

        Parameters
        ----------
        data : pd.DataFrame
            New observations containing the inputs to the response.

        Returns
        -------
        np.ndarray
            Response values in the same representation as `design_matrix`.
            Proportions have two columns, successes followed by trials.
            Use `evaluate_new_data()` when only trial counts are needed.

        Examples
        --------
        >>> data = pd.DataFrame({"y": [1, 2], "n": [3, 5]})
        >>> response = design_matrices("prop(y, n + 2) ~ 1", data).response
        >>> new = pd.DataFrame({"y": [2, 3], "n": [7, 9]})
        >>> response.evaluate_response(new).tolist()
        [[2, 9], [3, 11]]
        >>> response.evaluate_new_data(new[["n"]]).tolist()
        [9, 11]
        """
        component = self.component
        if self.kind == "proportion":
            proportion = component.call.eval(data, component.env)
            return proportion.eval()
        return component.eval_new_data(data)

    def evaluate_new_data(self, data):
        """Evaluate the trial counts of a proportion response on new data.

        Only the `trials` expression is evaluated. The new data can omit the
        successes and predictors unless they also appear in `trials`. To evaluate
        both successes and trials, use `evaluate_response()`.

        Parameters
        ----------
        data : pd.DataFrame
            New observations.

        Returns
        -------
        np.ndarray
            One trial count per observation.

        Examples
        --------
        >>> data = pd.DataFrame({"y": [1, 2], "n": [3, 4], "x": [0, 1]})
        >>> response = design_matrices("prop(y, trials=n + 2) ~ x", data).response
        >>> response.evaluate_new_data(pd.DataFrame({"n": [5, 7, 9]}))
        array([ 7,  9, 11])
        """
        if self.kind == "proportion":
            return self.term.term.eval_new_data(data)
        raise ValueError("Can't evaluate response term with kind different to 'proportion'")

    def as_dataframe(self):
        """Returns `self.design_matrix` as a pandas.DataFrame."""
        data = pd.DataFrame(self.design_matrix, columns=self.term.term.labels)
        return data

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.design_matrix, dtype, copy)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        entries = [
            f"name: {self.name}",
            f"kind: {self.kind}",
            f"shape: {self.design_matrix.shape}",
        ]
        if self.levels is not None:
            entries += [f"levels: {self.levels}"]
        msg = (
            f"ResponseMatrix{wrapify(spacify(multilinify(entries, '')))}\n\n"
            "To access the actual design matrix do 'np.array(this_obj)'"
        )
        return msg


class CommonEffectsMatrix:
    """Common-effects matrix.

    Parameters
    ----------
    terms : list
        A list of [Term](`formulae.terms.Term`) objects.


    Attributes
    ----------
    design_matrix : np.array
        A 2-dimensional numpy array containing the values of the design matrix.
    evaluated : bool
        Indicates if the terms have been evaluated at least once. The terms must have been evaluated
        before calling `self.evaluate_new_data()` because we must know the kind of each term
        to correctly handle the new data passed and the terms here.
    terms : dict
        A dictionary that holds all the terms passed at instantiation. The keys are given by the
        term names.
    """

    def __init__(self, terms):
        self.terms = {term.name: term for term in terms}
        self.data = None
        self.env = None
        self.design_matrix = None
        self.evaluated = False
        self.slices = {}

    def evaluate(self, data, env):
        """Obtain design matrix for common effects.

        Uses `self.terms` inside the data mask provided by `data` and updates
        `self.design_matrix`. This method also sets the values of `self.data` and
        `self.env`.

        It also populates the dictionary `self.slices` ...

        Parameters
        ----------
        data : pandas.DataFrame
            The data frame where variables are taken from
        env : Environment
            The environment where values and functions are taken from.
        """
        self.data = data
        self.env = env
        self.design_matrix = np.column_stack([term.data for term in self.terms.values()])
        start = 0
        for term in self.terms.values():
            if term.data.ndim == 2:
                delta = term.data.shape[1]
            else:
                delta = 1
            self.slices[term.name] = slice(start, start + delta)
            start += delta
        self.evaluated = True

    def evaluate_new_data(self, data):
        """Evaluates common terms with new data and return a new instance of
        `CommonEffectsMatrix`.

        This method is intended to be used to obtain design matrices for new data and obtain
        out of sample predictions. Stateful transformations are properly handled if present in any
        of the terms, which means parameters involved in the transformation are not overwritten with
        the new data.

        Parameters
        ----------
        data : pandas.DataFrame
            The data frame where variables are taken from

        Returns
        -------
        new_instance : CommonEffectsMatrix
            A new instance of `CommonEffectsMatrix` whose design matrix is obtained with the
            values in the new data set.
        """
        if not self.evaluated:
            raise ValueError("Can't evaluate new data on unevaluated matrix.")
        new_instance = self.__class__(self.terms.values())
        new_instance.data = data
        new_instance.env = self.env
        new_instance.design_matrix = np.column_stack(
            [t.eval_new_data(data) for t in self.terms.values()]
        )
        new_instance.slices = self.slices
        new_instance.evaluated = True
        return new_instance

    def as_dataframe(self):
        """Returns `self.design_matrix` as a pandas.DataFrame."""
        colnames = [term.labels for term in self.terms.values()]
        data = pd.DataFrame(self.design_matrix, columns=list(flatten_list(colnames)))
        return data

    def __getitem__(self, term):
        """Get the sub-matrix that corresponds to a given term.

        Parameters
        ----------
        term : str
            The name of the term.

        Returns
        -------
        matrix : np.array
            A 2-dimensional numpy array that represents the sub-matrix corresponding to the
            term passed.
        """
        if term not in self.slices:
            raise ValueError(f"'{term}' is not a valid term name")
        return self.design_matrix[:, self.slices[term]]

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.design_matrix, dtype, copy)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        entries = []
        for name, term in self.terms.items():
            content = [f"kind: {term.kind}"]
            if hasattr(term, "levels") and term.levels is not None:
                content += [f"levels: {term.levels}"]
            content += [slice_to_column(self.slices[name])]
            entries += [f"{name}{wrapify(spacify(multilinify(content, '')))}"]
        msg = (
            f"CommonEffectsMatrix with shape {self.design_matrix.shape}\n"
            f"Terms:{spacify(multilinify(entries, ''))}\n\n"
            "To access the actual design matrix do 'np.array(this_obj)'"
        )
        return msg


class GroupEffectsMatrix:
    """Group-specific-effects matrix.

    The sub-matrix that corresponds to a specific group effect can be accessed by
    `self[term_name]`, for example `self["1|g"]`.

    Parameters
    ----------
    terms : list
        A list of [GroupSpecificTerm](`formulae.terms.GroupSpecificTerm`) objects.

    Attributes
    ----------
    design_matrix : scipy.sparse.csr_matrix
        The design matrix in CSR format.
    evaluated : bool
        Indicates if the terms have been evaluated at least once. The terms must have been evaluated
        before calling `self.evaluate_new_data()` because we must know the kind of each term
        to correctly handle the new data passed and the terms here.
    terms : dict
        A dictionary that holds all the group specific terms. The keys are given by the term names.
    factors_with_new_levels : tuple
        Names of grouping factors with levels absent from the original fit, even when
        evaluating new data on a previous prediction.
    """

    def __init__(self, terms):
        self.terms = {term.name: term for term in terms}
        self.data = None
        self.env = None
        self.design_matrix = None
        self.slices = {}
        self.evaluated = False
        self.factors_with_new_levels = tuple()

    def evaluate(self, data, env):
        """Evaluate group specific terms.

        This evaluates `self.terms` inside the data mask provided by `data` and the environment
        `env`. It updates `self.design_matrix` with the result from the evaluation of each
        term.

        This method also sets the values of `self.data` and `self.env`. It also populates
        the dictionary `self.slices` with the columns each term occupies in the design matrix.

        Parameters
        ----------
        data : pandas.DataFrame
            The data frame where variables are taken from
        env : Environment
            The environment where values and functions are taken from.
        """
        self.data = data
        self.env = env
        self.design_matrix = sparse.hstack([term.data for term in self.terms.values()])
        start = 0
        for term in self.terms.values():
            delta = term.data.shape[1]
            self.slices[term.name] = slice(start, start + delta)
            start += delta
        self.evaluated = True

    def evaluate_new_data(self, data):
        """Evaluates group specific terms with new data and return a new instance of
        `GroupEffectsMatrix`.

        This method is intended to be used to obtain design matrices for new data and obtain
        out of sample predictions. Stateful transformations are properly handled if present in any
        of the group specific terms, which means parameters involved in the transformation are not
        overwritten with the new data.

        Parameters
        ----------
        data : pandas.DataFrame
            The data frame where variables are taken from

        Returns
        -------
        new_instance : GroupEffectsMatrix
            A new instance of `GroupEffectsMatrix` whose design matrix is obtained with the values
            in the new data set.
        """
        if not self.evaluated:
            raise ValueError("Can't evaluate new data on unevaluated matrix.")

        new_instance = self.__class__(self.terms.values())
        new_instance.data = data
        new_instance.env = self.env

        start = 0
        matrices_to_stack = []
        factors_with_new_levels = []

        for term in self.terms.values():
            term_matrix = term.eval_new_data(data)
            delta = term_matrix.shape[1]
            matrices_to_stack.append(term_matrix)

            # The term retains its fitted width even when self is a previous prediction.
            if delta > term.data.shape[1] and term.factor.name not in factors_with_new_levels:
                factors_with_new_levels.append(term.factor.name)

            new_instance.slices[term.name] = slice(start, start + delta)
            start += delta

        new_instance.factors_with_new_levels = tuple(factors_with_new_levels)
        new_instance.design_matrix = sparse.hstack(matrices_to_stack)
        new_instance.evaluated = True
        return new_instance

    def as_dataframe(self):
        """Returns `self.design_matrix` as a pandas.DataFrame."""
        columns = []
        for term in self.terms.values():
            columns.extend(term.labels)
        return pd.DataFrame(np.asarray(self), columns=columns)

    def __getitem__(self, term):
        """Get the sub-matrix that corresponds to a given term.

        Parameters
        ----------
        term : str
            The name of a group specific term.

        Returns
        -------
        matrix : scipy.sparse.csr_matrix
            The sub-matrix corresponding to the term passed.
        """
        if term not in self.slices:
            raise ValueError(f"'{term}' is not a valid term name")
        return self.design_matrix[:, self.slices[term]]

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Converting a sparse group matrix to a dense array requires a copy.")
        return np.asarray(self.design_matrix.toarray(), dtype=dtype)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        entries = []
        for name, term in self.terms.items():
            has_levels = hasattr(term.expr, "levels") and term.expr.levels is not None
            groups = term.groups
            term_slice = self.slices[name]
            if term.factor.name in self.factors_with_new_levels:
                groups = groups + ["__NEW_FACTOR_GROUP__"]
            content = [f"kind: {term.kind}", f"groups: {groups}"]
            if has_levels:
                content += [f"levels: {term.expr.levels}"]
            content += [slice_to_column(term_slice)]
            entries += [f"{name}{wrapify(spacify(multilinify(content, '')))}"]
        msg = (
            f"GroupEffectsMatrix with shape {self.design_matrix.shape}\n"
            f"Terms:{spacify(multilinify(entries, ''))}\n\n"
            "To access the actual design matrix do 'np.array(this_obj)'"
        )
        return msg


def design_matrices(formula, data, na_action="drop", env=0, extra_namespace=None, *, terms=None):
    """Parse and materialize a model formula into a `DesignMatrices`.

    A `DesignMatrices` object contains objects representing the response and
    the design matrices for both the common and group specific effects.

    Parameters
    ----------
    formula : str
        A model formula.
    data : pandas.DataFrame
        The data frame where variables in the formula are taken from.
    na_action : str
        Describes what to do with missing values in `data`. `"drop"` means to drop
        all rows with a missing value, `"error"` means to raise an error,
        `"pass"` means to keep all. Defaults to `"drop"`.
    env : integer
        The number of environments we walk up in the stack starting from the function's caller
        to capture the environment where formula is evaluated. Defaults to 0 which means
        the evaluation environment is the environment where `design_matrices` is called.
    extra_namespace : dict
        Additional user supplied transformations to include in the environment where the formula
        is evaluated. Defaults to `None`.
    terms : mapping, optional
        Map each matrix predictor to the names of distinct real numeric columns in
        `data`, in the desired order. Lists, tuples and pandas Index objects are supported.
        Predictor names must be Python identifiers other than keywords or `Intercept`.
        A predictor used in the formula cannot share its name with a data column.
        Matrix predictors can appear in interactions and as group-specific slopes.
        Defaults to `None`.

    Returns
    -------
    design : DesignMatrices
        An instance of `DesignMatrices` that contains the design matrix or matrices described by
        `formula`.

    Examples
    --------
    >>> import pandas as pd
    >>> from formulae import design_matrices
    >>> data = pd.DataFrame({"y": [1, 2], "x": [10, 20], "z": [2, 3]})
    >>> design = design_matrices("y ~ sensors", data, terms={"sensors": ["z", "x"]})
    >>> design.common["sensors"].tolist()
    [[2, 10], [3, 20]]
    >>> design.common.terms["sensors"].labels
    ['z', 'x']
    >>> new = pd.DataFrame({"x": [80], "z": [11]})
    >>> design.common.evaluate_new_data(new)["sensors"].tolist()
    [[11, 80]]
    """

    if not isinstance(formula, str):
        raise ValueError("'formula' must be a string.")

    if len(formula) == 0:
        raise ValueError("'formula' cannot be an empty string.")

    if not isinstance(data, pd.DataFrame):
        raise ValueError("'data' must be a pandas.DataFrame.")

    if data.shape[0] == 0:
        raise ValueError("'data' does not contain any observation.")

    if na_action not in ["drop", "error", "pass"]:
        raise ValueError("'na_action' must be either 'drop', 'error' or 'pass'")

    extra_namespace = extra_namespace or {}

    env = Environment.capture(env, reference=1)
    env = env.with_outer_namespace(extra_namespace)

    description = model_description(formula, terms=terms)

    # Check only the predictors that survived formula resolution, before subsetting data.
    if terms:
        components = description.common_components
        for term in description.group_terms:
            if isinstance(term.expr, Term):
                components.extend(term.expr.components)

        for component in components:
            if isinstance(component, MatrixVariable) and component.name in data.columns:
                raise ValueError(f"Matrix term '{component.name}' is also a data column.")

    # Incomplete rows are calculated using columns involved in model formula only
    cols_to_select = description.var_names.intersection(set(data.columns))
    data = data[list(cols_to_select)]

    incomplete_rows = data.isna().any(axis=1)
    incomplete_rows_n = incomplete_rows.sum()

    if incomplete_rows_n > 0:
        if na_action == "pass":
            _log.info(
                "Keeping %s/%s rows with at least one missing value in the dataset.",
                incomplete_rows_n,
                data.shape[0],
            )
        elif na_action == "drop":
            _log.info(
                "Automatically removing %s/%s rows from the dataset.",
                incomplete_rows_n,
                data.shape[0],
            )
            data = data[~incomplete_rows]
        else:
            raise ValueError(f"'data' contains {incomplete_rows_n} incomplete rows.")

    design = DesignMatrices(description, data, env)
    return design


# Utils
def spacify(string: str):
    return "  " + "  ".join(string.splitlines(True))


def multilinify(l, sep: str = ","):
    sep += "\n"
    return "\n" + sep.join(l)


def wrapify(string: str, width: int = 100):
    l = string.splitlines(True)
    wrapper = textwrap.TextWrapper(width=width)
    for idx, line in enumerate(l):
        if len(line) > width:
            leading_spaces = len(line) - len(line.lstrip(" "))
            wrapper.subsequent_indent = " " * (leading_spaces + 2)
            wrapped = wrapper.wrap(line)
            l[idx] = "\n".join(wrapped) + "\n"
    return "".join(l)


def slice_to_column(s: slice):
    if get_slice_width(s) > 1:
        return f"columns: {s.start}:{s.stop}"
    else:
        return f"column: {s.start}"


def get_slice_width(s: slice):
    return s.stop - s.start


def glue_and_align(key, value, width: int):
    key = str(key)
    value = str(value)
    key_n = len(key)
    value_n = len(value)
    if width > (key_n + value_n):
        return key + value.rjust(width - key_n)
    else:
        return key + value
