"""AST-whitelisted mathematical expression and variable-constraint evaluator.

Zero `eval()` / `exec()` calls. Safe for untrusted configs and AI-agent-generated
formulas, supporting arithmetic, comparisons, common math/RF helpers, and dynamic
variable-bound resolution with topological ordering & cycle detection.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sqrt": math.sqrt,
    "pow": pow,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "db": lambda x: 20.0 * math.log10(max(abs(float(x)), 1e-15)),
    "dB": lambda x: 20.0 * math.log10(max(abs(float(x)), 1e-15)),
    "db10": lambda x: 10.0 * math.log10(max(abs(float(x)), 1e-15)),
    "deg": math.degrees,
    "rad": math.radians,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed syntax, names, or operations."""


def _eval_node(node: ast.AST, variables: dict[str, float]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return float(node.value)
        raise UnsafeExpressionError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in variables:
            return float(variables[node.id])
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise UnsafeExpressionError(f"Unknown or disallowed name: {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, variables))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > 100.0:
            raise UnsafeExpressionError("Exponent magnitude exceeds safe limit (100)")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, variables) for v in node.values]
        if isinstance(node.op, ast.And):
            return 1.0 if all(vals) else 0.0
        if isinstance(node.op, ast.Or):
            return 1.0 if any(vals) else 0.0
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, variables)
        for op, comp in zip(node.ops, node.comparators):
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                raise UnsafeExpressionError(f"Unsupported comparison: {type(op).__name__}")
            right = _eval_node(comp, variables)
            if not fn(left, right):
                return 0.0
            left = right
        return 1.0
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body, variables) if _eval_node(node.test, variables) else _eval_node(node.orelse, variables)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise UnsafeExpressionError("Only direct whitelisted function calls are allowed")
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise UnsafeExpressionError(f"Disallowed function call: {node.func.id!r}")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not supported in expressions")
        args = [_eval_node(a, variables) for a in node.args]
        return float(fn(*args))
    raise UnsafeExpressionError(f"Disallowed expression construct: {type(node).__name__}")


def extract_names(expr: str) -> set[str]:
    """Extract variable identifiers referenced in `expr` (excluding safe functions/constants)."""
    tree = ast.parse(expr, mode="eval")
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _SAFE_FUNCS and node.id not in _SAFE_CONSTS:
            names.add(node.id)
    return names


def safe_eval(expr: str | int | float, variables: dict[str, float] | None = None) -> float:
    """Safely evaluate a numeric or formula expression with zero `eval()` usage."""
    if isinstance(expr, (int, float)) and not isinstance(expr, bool):
        return float(expr)
    text = str(expr or "").strip()
    if not text:
        return 0.0
    if len(text) > 512:
        raise UnsafeExpressionError("Expression exceeds maximum allowed length (512)")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax {text!r}: {exc}") from exc
    env = {k: float(v) for k, v in (variables or {}).items()}
    res = _eval_node(tree, env)
    val = float(res)
    if math.isnan(val):
        raise ValueError(f"Expression {text!r} evaluated to NaN")
    return val


def check_constraint(expr: str, context: dict[str, float]) -> tuple[bool, float]:
    """Evaluate a constraint expression.

    Returns `(feasible, violation)` where `violation == 0.0` when feasible and `> 0.0`
    proportional to violation magnitude for comparison constraints (`a <= b`, `a < b`,
    `a >= b`, `a > b`). Non-comparison expressions are treated as `expr <= 0`.
    """
    text = str(expr or "").strip()
    if not text:
        return True, 0.0
    tree = ast.parse(text, mode="eval")
    env = {k: float(v) for k, v in context.items()}
    body = tree.body
    if isinstance(body, ast.Compare) and len(body.ops) == 1 and len(body.comparators) == 1:
        lhs = float(_eval_node(body.left, env))
        rhs = float(_eval_node(body.comparators[0], env))
        op = body.ops[0]
        if isinstance(op, (ast.LtE, ast.Lt)):
            viol = max(0.0, lhs - rhs)
            ok = lhs <= rhs if isinstance(op, ast.LtE) else lhs < rhs
            return ok, viol if not ok else 0.0
        if isinstance(op, (ast.GtE, ast.Gt)):
            viol = max(0.0, rhs - lhs)
            ok = lhs >= rhs if isinstance(op, ast.GtE) else lhs > rhs
            return ok, viol if not ok else 0.0
        if isinstance(op, ast.Eq):
            viol = abs(lhs - rhs)
            return viol <= 1e-9, viol if viol > 1e-9 else 0.0
    val = float(_eval_node(tree, env))
    return val <= 0.0, max(0.0, val)


def resolve_variable_bounds(var_specs: list[dict[str, Any]], values: dict[str, float]) -> dict[str, tuple[float, float]]:
    """Resolve static or formula bounds `[lo, hi]` for every variable in topological order."""
    deps: dict[str, set[str]] = {}
    by_name = {v["name"]: v for v in var_specs}
    for v in var_specs:
        d: set[str] = set()
        for b in (v.get("bounds") or [0.0, 1.0])[:2]:
            if isinstance(b, str):
                d |= (extract_names(b) & by_name.keys())
        deps[v["name"]] = d

    order: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            raise ValueError(f"Cyclic variable bound dependency detected involving {name!r}")
        visiting.add(name)
        for dep in sorted(deps.get(name, ())):
            if dep != name:
                _visit(dep)
        visiting.remove(name)
        visited.add(name)
        order.append(name)

    for v in var_specs:
        _visit(v["name"])

    cur = dict(values)
    out: dict[str, tuple[float, float]] = {}
    for name in order:
        spec = by_name[name]
        b = spec.get("bounds") or [0.0, 1.0]
        lo = safe_eval(b[0], cur)
        hi = safe_eval(b[1], cur)
        if lo > hi:
            lo, hi = hi, lo
        out[name] = (lo, hi)
        if name in cur:
            cur[name] = min(max(float(cur[name]), lo), hi)
    return out
