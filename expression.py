"""Factor expression trees: parse / evaluate / random generation / mutation helpers."""
import ast

import numpy as np
import ops


class ConstantExpression(ValueError):
    """Raised when an expression is constant or otherwise non-useful."""
    pass


# Legacy / shorthand names -> phandas-modify operator names.
ALIASES = {
    "neg": "reverse",
    "sub": "subtract",
    "mul": "multiply",
    "div": "divide",
    "log": "s_log_1p",
    "log1p_abs": "s_log_1p",
    "cs_rank": "rank",
    "cs_zscore": "zscore",
    "delay": "ts_delay",
    "delta": "ts_delta",
    "ts_std": "ts_std_dev",
}


class Node:
    __slots__ = ("kind", "name", "children", "value")

    def __init__(self, kind, name=None, children=None, value=None):
        self.kind = kind  # 'call' | 'terminal' | 'window'
        self.name = name
        self.children = children or []
        self.value = value

    def to_str(self):
        if self.kind == "terminal":
            return self.name
        if self.kind == "window":
            return str(int(self.value))
        return f"{self.name}({', '.join(c.to_str() for c in self.children)})"

    def copy(self):
        return Node(self.kind, self.name, [c.copy() for c in self.children], self.value)


def nodes(tree):
    out = [tree]
    for c in tree.children:
        out.extend(nodes(c))
    return out


def complexity(tree):
    return len(nodes(tree))


def depth(tree):
    if not tree.children:
        return 1
    return 1 + max(depth(c) for c in tree.children)


def has_windows(tree):
    return any(n.kind == "window" for n in nodes(tree))


def scale_windows(tree, k):
    t = tree.copy()
    for n in nodes(t):
        if n.kind == "window":
            n.value = max(2, int(round(n.value * k)))
    return t


def evaluate(tree, data):
    if tree.kind == "terminal":
        return data[tree.name]
    if tree.kind == "window":
        return int(tree.value)
    fn = ops.OPS[tree.name]
    return fn(*[evaluate(c, data) for c in tree.children])


def unit(tree):
    """Return the unit string of a tree node."""
    if tree.kind == "terminal":
        return ops.UNITS[tree.name]
    if tree.kind == "window":
        raise ValueError("unit() called on window node")

    name = tree.name

    # Rank/zscore/ts_rank/ts_zscore/sign -> "score"
    if name in ("rank", "zscore", "ts_rank", "ts_zscore", "sign"):
        return "score"

    # Unary ops that preserve unit of child
    if name in ("reverse", "s_log_1p", "ts_delay", "ts_delta", "ts_mean",
                "ts_std_dev", "ts_sum", "ts_min", "ts_max", "ts_av_diff", "ts_decay_linear"):
        return unit(tree.children[0])

    # Binary ops
    if name == "divide":
        ua = unit(tree.children[0])
        ub = unit(tree.children[1])
        return "score" if ua == ub else "mixed"

    if name == "multiply":
        ua = unit(tree.children[0])
        ub = unit(tree.children[1])
        if ua == "score" and ub != "mixed":
            return ub
        if ub == "score" and ua != "mixed":
            return ua
        if ua == "score" and ub == "score":
            return "score"
        return "mixed"

    if name in ("add", "subtract"):
        ua = unit(tree.children[0])
        ub = unit(tree.children[1])
        if ua == ub and ua != "mixed":
            return ua
        raise ValueError(f"unit mismatch in {name}: {ua} vs {ub}")

    raise ValueError(f"unknown op for unit: {name}")


def validate(tree, allow_raw=False):
    if tree.kind == "window":
        raise ValueError("bare integer not allowed here (windows only as 2nd arg of ts ops)")
    if tree.kind == "terminal":
        if tree.name in ops.TERMINALS:
            return
        if tree.name in ops.RAW_TERMINALS and allow_raw:
            return
        raise ValueError(f"unknown terminal: {tree.name}" +
                        ("" if allow_raw else " (raw terminal not allowed: " + tree.name + ")"))
    if tree.name in ops.BINARY:
        if len(tree.children) != 2:
            raise ValueError(f"{tree.name} needs 2 args")
        for c in tree.children:
            validate(c, allow_raw)
    elif tree.name in ops.UNARY:
        if len(tree.children) != 1:
            raise ValueError(f"{tree.name} needs 1 arg")
        validate(tree.children[0], allow_raw)
    elif tree.name in ops.TS:
        if len(tree.children) != 2 or tree.children[1].kind != "window":
            raise ValueError(f"{tree.name} needs (series, integer_window)")
        if int(tree.children[1].value) < 2:
            raise ValueError("window must be >= 2")
        validate(tree.children[0], allow_raw)
    else:
        raise ValueError(f"unknown op: {tree.name}")

    # Validate units (will raise on mismatch)
    unit(tree)


def parse(expr_str, allow_raw=True):
    t = ast.parse(expr_str, mode="eval")

    def conv(n):
        if isinstance(n, ast.Expression):
            return conv(n.body)
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name):
                raise ValueError("only simple function calls allowed")
            name = ALIASES.get(n.func.id, n.func.id)
            if name not in ops.OPS:
                raise ValueError(f"unknown op: {n.func.id}")
            return Node("call", name, [conv(a) for a in n.args])
        if isinstance(n, ast.Name):
            return Node("terminal", n.id)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return Node("window", value=int(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            inner = conv(n.operand)
            if inner.kind == "window":
                inner.value = -inner.value
                return inner
            return Node("call", "reverse", [inner])
        raise ValueError(f"unsupported syntax: {ast.dump(n)}")

    tree = conv(t)
    validate(tree, allow_raw=allow_raw)
    return tree


def random_expr(rng, max_depth=4, terminals=None, _depth=1):
    """rng: random.Random instance. terminals default ops.TERMINALS.
    Generates trees that pass validate()."""
    if terminals is None:
        terminals = ops.TERMINALS

    if _depth >= max_depth or (_depth > 1 and rng.random() < 0.3):
        return Node("terminal", rng.choice(terminals))
    r = rng.random()
    if r < 0.35:
        name = rng.choice(ops.BINARY)
        if name in ("add", "subtract"):
            # For add/subtract, try to match units
            left = random_expr(rng, max_depth, terminals, _depth + 1)
            left_unit = unit(left)

            # Try up to 20 times to find a right child with same unit
            right = None
            for attempt in range(20):
                candidate = random_expr(rng, max_depth, terminals, _depth + 1)
                try:
                    right_unit = unit(candidate)
                    if right_unit == left_unit and right_unit != "mixed":
                        right = candidate
                        break
                except ValueError:
                    pass

            # No unit match: rank-wrap both sides if depth allows, otherwise
            # (children must be terminals) pick a terminal of the left's unit.
            if right is None:
                if _depth + 2 <= max_depth:
                    left = Node("call", "rank", [random_expr(rng, max_depth, terminals, _depth + 2)])
                    right = Node("call", "rank", [random_expr(rng, max_depth, terminals, _depth + 2)])
                else:
                    same = [t for t in terminals if ops.UNITS[t] == left_unit] or [left.name]
                    right = Node("terminal", rng.choice(same))

            return Node("call", name, [left, right])
        else:
            return Node("call", name, [random_expr(rng, max_depth, terminals, _depth + 1),
                                       random_expr(rng, max_depth, terminals, _depth + 1)])
    if r < 0.6:
        name = rng.choice(ops.UNARY)
        return Node("call", name, [random_expr(rng, max_depth, terminals, _depth + 1)])
    name = rng.choice(ops.TS)
    return Node("call", name, [random_expr(rng, max_depth, terminals, _depth + 1),
                               Node("window", value=rng.choice(ops.WINDOWS))])


def nonneg(tree):
    """Return True if tree is guaranteed non-negative."""
    if tree.kind == "terminal":
        return tree.name in ops.NONNEG_TERMINALS
    if tree.kind == "window":
        return False

    name = tree.name

    # rank is always in [0, 1]
    if name == "rank":
        return True

    # ts_std_dev is always >= 0
    if name == "ts_std_dev":
        return True

    # Unary ops that preserve non-negativity
    if name in ("ts_mean", "ts_sum", "ts_min", "ts_max", "ts_decay_linear", "ts_delay"):
        return nonneg(tree.children[0])

    # add/multiply preserve non-negativity if both children are
    if name in ("add", "multiply"):
        return all(nonneg(c) for c in tree.children)

    # divide preserves if both are
    if name == "divide":
        return all(nonneg(c) for c in tree.children)

    return False


def canonicalize(tree):
    """Apply canonicalization rewrites bottom-up. Returns a NEW tree."""
    if tree.kind != "call":
        return tree.copy()

    # Recursively canonicalize children
    new_children = [canonicalize(c) for c in tree.children]
    t = Node("call", tree.name, new_children)

    # Apply rewrites repeatedly until no changes
    changed = True
    while changed:
        changed = False
        name = t.name

        # rank(rank(x)) -> rank(x)
        if name == "rank" and t.children[0].kind == "call" and t.children[0].name == "rank":
            t = t.children[0]
            changed = True
            continue

        # rank(zscore(x)) -> rank(x)
        if name == "rank" and t.children[0].kind == "call" and t.children[0].name == "zscore":
            t = Node("call", "rank", [t.children[0].children[0]])
            changed = True
            continue

        # rank(s_log_1p(x)) -> rank(x)
        if name == "rank" and t.children[0].kind == "call" and t.children[0].name == "s_log_1p":
            t = Node("call", "rank", [t.children[0].children[0]])
            changed = True
            continue

        # zscore(zscore(x)) -> zscore(x)
        if name == "zscore" and t.children[0].kind == "call" and t.children[0].name == "zscore":
            t = t.children[0]
            changed = True
            continue

        # reverse(reverse(x)) -> x
        if name == "reverse" and t.children[0].kind == "call" and t.children[0].name == "reverse":
            t = t.children[0].children[0]
            changed = True
            continue

        # sign(sign(x)) -> sign(x)
        if name == "sign" and t.children[0].kind == "call" and t.children[0].name == "sign":
            t = t.children[0]
            changed = True
            continue

        # sign(reverse(x)) -> reverse(sign(x))
        if name == "sign" and t.children[0].kind == "call" and t.children[0].name == "reverse":
            t = Node("call", "reverse", [Node("call", "sign", [t.children[0].children[0]])])
            changed = True
            continue

        # sign(s_log_1p(x)) -> sign(x)
        if name == "sign" and t.children[0].kind == "call" and t.children[0].name == "s_log_1p":
            t = Node("call", "sign", [t.children[0].children[0]])
            changed = True
            continue

    # Check for ConstantExpression cases
    # sign(y) with nonneg(y) True
    if t.name == "sign" and nonneg(t.children[0]):
        raise ConstantExpression(f"sign of non-negative value: {t.to_str()}")

    # subtract(a, b) where a.to_str() == b.to_str()
    if t.name == "subtract" and t.children[0].to_str() == t.children[1].to_str():
        raise ConstantExpression(f"subtract with identical operands: {t.to_str()}")

    # divide(a, b) where a.to_str() == b.to_str()
    if t.name == "divide" and t.children[0].to_str() == t.children[1].to_str():
        raise ConstantExpression(f"divide with identical operands: {t.to_str()}")

    return t


def core(tree):
    """Remove outer chain of rank/zscore/s_log_1p/reverse repeatedly."""
    t = tree.copy()
    while t.kind == "call" and t.name in ("rank", "zscore", "s_log_1p", "reverse"):
        t = t.children[0]
    return t


def signal_key(tree):
    """Return signal_key = core(canonicalize(tree)).to_str()."""
    return core(canonicalize(tree)).to_str()


def normal_form(tree):
    """Return rank(core(canonicalize(tree)))."""
    return Node("call", "rank", [core(canonicalize(tree))])


def evaluate_factor(tree, fields):
    """Evaluate tree, replace ±inf with NaN, apply eligibility mask if present."""
    result = evaluate(tree, fields)
    # Replace infinities with NaN
    result = result.where(result.abs() != np.inf)
    # Apply eligibility mask if present
    if "eligible" in fields:
        result = result.where(fields["eligible"])
    return result
