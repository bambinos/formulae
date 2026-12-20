import keyword
from collections.abc import Iterable, Mapping, Set

from formulae.terms.terms import Model, _encoding_name

from formulae.scanner import Scanner
from formulae.parser import Parser
from formulae.resolver import Resolver


def _normalize_terms(terms):
    if terms is None:
        return {}
    if not isinstance(terms, Mapping):
        raise TypeError("'terms' must be a mapping of names to ordered collections of columns.")

    result = {}
    for name, columns in terms.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or keyword.iskeyword(name)
            or name == "Intercept"
        ):
            raise ValueError(f"Invalid matrix term name: {name!r}.")

        if isinstance(columns, (str, bytes, Mapping, Set)) or not isinstance(columns, Iterable):
            raise TypeError(f"Expected an ordered collection of columns for term '{name}'.")

        columns = tuple(columns)
        if not columns:
            raise ValueError(f"Term '{name}' requires at least one column.")

        seen = set()
        for column in columns:
            if not isinstance(column, str) or not column:
                raise ValueError(f"Invalid column name {column!r} for term '{name}'.")
            if column in seen:
                raise ValueError(f"Duplicate column '{column}' in term '{name}'.")
            seen.add(column)

        result[name] = columns

    return result


def model_description(formula, *, terms=None):
    """Interpret model formula and obtain a model description.

    This function receives a string with a formula describing a statistical
    model and returns an object of class `Model` that describes the
    model interpreted from the formula.

    Parameters
    ----------
    formula : str
        A string with a model description in formula language.
    terms : mapping, optional
        Map each matrix predictor to an ordered collection of column names, such as
        a list, tuple, or pandas Index. Predictor names must be Python identifiers
        other than keywords or `Intercept`. Each selected column must contain real
        numeric values. Only selections used in the formula contribute to `var_names`.
        Defaults to `None`.

    Returns
    -------
    model : Model
        The internal description of the model.

    Examples
    --------
    >>> from formulae import model_description
    >>> model = model_description("y ~ sensors", terms={"sensors": ["z", "x"]})
    >>> sorted(model.var_names)
    ['x', 'y', 'z']
    >>> model.common_terms[1].components[0].columns
    ('z', 'x')
    """

    terms = _normalize_terms(terms)
    expression = Parser(Scanner(formula).scan(), source=formula).parse()
    description = Resolver(expression, terms).resolve()

    if not isinstance(description, Model):
        description = Model(description)

    # Downstream users identify grouping factors by name, including when predicting new levels.
    grouping_names = {}
    for term in description.group_terms:
        factor = term.factor
        factor.name = grouping_names.setdefault(_encoding_name(factor), factor.name)

    return description
