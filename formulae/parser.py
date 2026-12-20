# inconsistently raises this problem
# pylint: disable=relative-beyond-top-level
from .expr import Assign, Grouping, Binary, Unary, Call, Variable, QuotedName, Literal
from .token import Token
from .utils import listify


class ParseError(Exception):
    pass


class Parser:  # pylint: disable=too-many-public-methods
    """Parses a sequence of Tokens and returns an abstract syntax tree.

    Parameters
    ----------
    tokens : list
        A list populated with objects of class Token as returned by scanner.Scanner.
    source : str, optional
        The original formula. Used to preserve the spelling of function call labels.
    """

    def __init__(self, tokens, source=None):
        self.current = 0
        self.tokens = tokens
        self.source = source
        # pass options to understand custom functionality

    def at_end(self):
        return self.peek().kind == "EOF"

    def advance(self):  # pylint: disable=inconsistent-return-statements
        if not self.at_end():
            self.current += 1
            return self.tokens[self.current - 1]

    def peek(self):
        """Returns the Token we are about to consume"""
        return self.tokens[self.current]

    def previous(self):
        """Returns the last Token we consumed"""
        return self.tokens[self.current - 1]

    def check(self, types):
        # Checks multiple types at once
        if self.at_end():
            return False
        return self.peek().kind in listify(types)

    def match(self, types):
        if self.check(types):
            self.advance()
            return True
        else:
            return False

    def consume(self, kind, message):
        """Consumes the next Token

        First, it checks if the next Token is of the expected kind.
        If True, it calls self.advance() and it's Saul Goodman.
        Otherwise, we've found an error.
        """
        if self.check(kind):
            return self.advance()
        else:
            raise ParseError(message)

    def parse(self):
        """Parse a sequence of Tokens

        Returns
        -------
        An object of class expr.Expr describing the parsed AST.
        """
        return self.expression()

    def expression(self):
        return self.assignment()

    def assignment(self):
        expr = self.tilde()
        if self.match("EQUAL"):
            right = self.addition()
            if isinstance(expr, Variable):
                return Assign(expr, right)
            else:
                raise ParseError("Invalid assignment target.")
        return expr

    def tilde(self):
        expr = self.random_effect()
        if self.match("TILDE"):
            operator = self.previous()
            right = self.addition()
            expr = Binary(expr, operator, right)
        return expr

    def random_effect(self):
        expr = self.comparison()
        while self.match(["PIPE"]):
            operator = self.previous()
            right = self.comparison()
            expr = Binary(expr, operator, right)
        return expr

    def comparison(self):
        expr = self.addition()
        while self.match(
            ["EQUAL_EQUAL", "BANG_EQUAL", "LESS_EQUAL", "LESS", "GREATER_EQUAL", "GREATER"]
        ):
            operator = self.previous()
            right = self.addition()
            expr = Binary(expr, operator, right)
        return expr

    def addition(self):
        expr = self.multiplication()
        while self.match(["MINUS", "PLUS"]):
            operator = self.previous()
            right = self.multiplication()
            expr = Binary(expr, operator, right)
        return expr

    def multiplication(self):
        expr = self.interaction()
        while self.match(["STAR", "SLASH"]):
            operator = self.previous()
            right = self.interaction()
            expr = Binary(expr, operator, right)
        return expr

    def interaction(self):
        expr = self.multiple_interaction()
        while self.match(["COLON"]):
            operator = self.previous()
            right = self.multiple_interaction()
            expr = Binary(expr, operator, right)
        return expr

    def multiple_interaction(self):
        expr = self.unary()
        while self.match(["STAR_STAR"]):
            operator = self.previous()
            right = self.unary()
            expr = Binary(expr, operator, right)
        return expr

    def unary(self):
        if self.match(["PLUS", "MINUS"]):
            operator = self.previous()
            right = self.unary()
            return Unary(operator, right)
        return self.call()

    def call(self):
        start = self.peek().start
        expr = self.primary()
        while True:
            if self.match("LEFT_PAREN"):
                expr = self.finishcall(expr, start)
            else:
                break
        return expr

    def finishcall(self, expr, start=None):
        args = []
        if not self.check("RIGHT_PAREN"):
            while True:
                args.append(self.expression())
                if not self.match("COMMA"):
                    break
        close = self.consume("RIGHT_PAREN", "Expect ')' after arguments.")
        source = None
        if self.source is not None and start is not None and close.start is not None:
            source = self.source[start : close.start + 1]
        return Call(expr, args, source=source)

    def primary(self):  # pylint: disable=too-many-return-statements
        if self.match("IDENTIFIER"):
            identifier = self.previous()
            if self.match("LEFT_BRACKET"):
                level = self.primary()
                if isinstance(level, Literal) and not isinstance(level.value, str):
                    raise ParseError("Subset notation only allows a string or an identifer.")

                if isinstance(level, Variable):
                    if level.level is not None:
                        raise ParseError("Are you using nested brackets? Why?")
                    level = Literal(level.name.lexeme)

                self.consume("RIGHT_BRACKET", "Expect ']' after level name.")
                return Variable(identifier, level)
            else:
                return Variable(self.previous())
        elif self.match("NUMBER"):
            return Literal(self.previous().literal)
        elif self.match("STRING"):
            token = self.previous()
            return Literal(token.literal, lexeme=token.lexeme)
        elif self.match("BQNAME"):
            return QuotedName(self.previous())
        elif self.match("PYTHON_LITERAL"):
            return Literal(self.previous().literal)
        elif self.match("LEFT_PAREN"):
            expr = self.expression()
            self.consume("RIGHT_PAREN", "Expect ')' after expression.")
            return Grouping(expr)
        elif self.match("LEFT_BRACE"):
            # {x + 1} is translated to I(x + 1) and then we resolve the latter.
            expr = self.expression()
            self.consume("RIGHT_BRACE", "Expect '}' after expression.")
            return Call(Variable(Token("IDENTIFIER", "I")), [expr])
        else:  # pragma: no cover
            raise ParseError(f"Don't know how to parse '{self.peek().lexeme}'")
