"""Safe arithmetic. The LLM only writes the *expression*; Python does the maths."""
import ast
import math
import operator as op

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_UN = {ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {"exp": math.exp, "log": math.log, "ln": math.log, "sqrt": math.sqrt, "log2": math.log2,
          "abs": abs, "round": round, "min": min, "max": max}
_CONST = {"pi": math.pi, "e": math.e}


class CalcError(ValueError):
    pass


def safe_eval(expr: str) -> float:
    expr = expr.replace("×", "*").replace("−", "-").replace("÷", "/").replace("^", "**").replace(",", "")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise CalcError(f"bad expression: {e}")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise CalcError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in _CONST:
            return _CONST[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise CalcError("unsupported syntax in expression")

    try:
        return float(ev(tree))
    except ZeroDivisionError:
        raise CalcError("division by zero")


def fmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}".replace(",", "") if abs(x) < 1e4 else f"{int(round(x)):,}"
    return f"{x:.4f}".rstrip("0").rstrip(".")
