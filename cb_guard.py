"""Opt-in checks of explicit steps. No eval, source code execution or hidden traces."""

import ast
import operator
import re
from fractions import Fraction

from contract import LABELS
from critic import ALERTS, review

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
CMP = {
    "=": operator.eq,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


def _number(text):
    text = text.strip().replace(",", ".")
    if not re.fullmatch(r"[\d+\-*/(). \t]+", text, re.ASCII):
        raise ValueError

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            raw = ast.get_source_segment(text, node)
            if not re.fullmatch(r"[0-9]{1,24}(?:\.[0-9]{1,18})?", raw):
                raise ValueError
            return Fraction(raw)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError

    return visit(ast.parse(text, mode="eval").body)


def arithmetic(claim):
    if not isinstance(claim, str) or len(claim) > 220:
        return None
    s = (
        claim.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("≤", "<=")
        .replace("≥", ">=")
    )
    parts = re.split(r"(==|!=|>=|<=|=|<|>)", s)
    if len(parts) != 3:
        return None
    try:
        a, b = _number(parts[0]), _number(parts[2])
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return dict(
        label="A" if CMP[parts[1]](a, b) else "B",
        left=str(a),
        right=str(b),
        operator=parts[1],
    )


def check_steps(client, temp, context, steps):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("Нужно от 1 до 8 явных шагов")
    if not all(
        isinstance(s, str) and s.strip() and len(s) <= 20000 for s in [context, *steps]
    ):
        raise ValueError("Нужны непустые строки условия и шагов")
    out = []
    first = None
    for i, claim in enumerate(steps, 1):
        exact = arithmetic(claim)
        if exact:
            action = "pass" if exact["label"] == "A" else "recheck"
            row = dict(
                claim=claim,
                method="arithmetic",
                verdict=LABELS[exact["label"]],
                action=action,
                calculation=exact,
                feedback="Равенство или сравнение проверено точно. Связь с исходными данными проверь отдельно.",
            )
        else:
            row = dict(method="model", **review(client, temp, context, claim))
        row["step"] = i
        if row["action"] in ALERTS and first is None:
            first = i
        out.append(row)
    return dict(first_alert=first, checks=out)
