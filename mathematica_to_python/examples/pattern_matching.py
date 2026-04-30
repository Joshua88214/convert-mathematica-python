"""
examples/pattern_matching.py
=============================
Pattern matching & functional programming: Mathematica → Python.

Mathematica Reference → Python Equivalent
------------------------------------------
Cases[list, pattern]            → [x for x in lst if matches(x)]
Select[list, crit]              → filter(crit, lst)  /  list comp.
Map[f, list]                    → map(f, lst)  /  [f(x) for x in lst]
Apply[f, list]                  → f(*lst)
Nest[f, x, n]                   → manual loop / functools.reduce
NestList[f, x, n]               → itertools.accumulate
Fold[f, x0, list]               → functools.reduce
FoldList[f, x0, list]           → itertools.accumulate
StringMatchQ[str, pattern]      → re.fullmatch / re.match
StringCases[str, pattern]       → re.findall
StringReplace[str, rules]       → re.sub
FixedPointList[f, x]            → manual iteration
Position[list, elem]            → [i for i,v in enumerate(lst) if v==elem]
Flatten[list]                   → list(itertools.chain.from_iterable)
Transpose[list]                 → list(zip(*lst))
Union[list]                     → sorted(set(lst))
Complement[A, B]                → set(A) - set(B)
Intersection[A, B]              → set(A) & set(B)
"""

import re
import itertools
import functools
from typing import Callable, Any, Sequence


# ---------------------------------------------------------------------------
# Map / Apply / Select / Cases
# ---------------------------------------------------------------------------

def mma_map(f: Callable, lst: list) -> list:
    """
    Mathematica: Map[f, list]  /  f /@ list

    Example
    -------
    >>> mma_map(lambda x: x**2, [1, 2, 3, 4])
    [1, 4, 9, 16]
    """
    return list(map(f, lst))


def mma_apply(f: Callable, lst: list) -> Any:
    """
    Mathematica: Apply[f, list]  /  f @@ list

    Unpacks the list as positional arguments.

    Example
    -------
    # Mathematica: Apply[Plus, {1, 2, 3}]  →  6
    >>> mma_apply(sum, [[1, 2, 3]])
    6
    >>> mma_apply(lambda a, b, c: a*b*c, [2, 3, 4])
    24
    """
    return f(*lst)


def select(lst: list, criterion: Callable[[Any], bool]) -> list:
    """
    Mathematica: Select[list, criterion]

    Example
    -------
    # Mathematica: Select[Range[10], EvenQ]
    >>> select(range(1, 11), lambda x: x % 2 == 0)
    [2, 4, 6, 8, 10]
    """
    return [x for x in lst if criterion(x)]


def cases(lst: list, pattern_fn: Callable[[Any], bool]) -> list:
    """
    Mathematica: Cases[list, pattern]

    Since Python doesn't have symbolic patterns, pattern_fn is a predicate.

    Example
    -------
    # Mathematica: Cases[{1, "a", 2.5, 3, "b"}, _Integer]
    >>> cases([1, "a", 2.5, 3, "b"], lambda x: isinstance(x, int))
    [1, 3]
    """
    return [x for x in lst if pattern_fn(x)]


def position(lst: list, value: Any) -> list:
    """
    Mathematica: Position[list, value]

    Returns all indices (0-based) where value appears.

    Example
    -------
    # Mathematica: Position[{a, b, a, c, a}, a]  →  {{1},{3},{5}} (1-indexed)
    >>> position([1, 2, 1, 3, 1], 1)
    [0, 2, 4]
    """
    return [i for i, v in enumerate(lst) if v == value]


# ---------------------------------------------------------------------------
# Nest / NestList / Fold / FoldList
# ---------------------------------------------------------------------------

def nest(f: Callable, x: Any, n: int) -> Any:
    """
    Mathematica: Nest[f, x, n]

    Applies f n times: f(f(f(...f(x)...)))

    Example
    -------
    # Mathematica: Nest[# + 1 &, 0, 5]  → 5
    >>> nest(lambda x: x + 1, 0, 5)
    5

    # Mathematica: Nest[Sqrt, 256, 3]  → 2.0
    >>> import math; nest(math.sqrt, 256, 3)
    2.0
    """
    for _ in range(n):
        x = f(x)
    return x


def nest_list(f: Callable, x: Any, n: int) -> list:
    """
    Mathematica: NestList[f, x, n]

    Returns [x, f(x), f(f(x)), ..., f^n(x)] (n+1 elements)

    Example
    -------
    # Mathematica: NestList[# * 2 &, 1, 5]  → {1, 2, 4, 8, 16, 32}
    >>> nest_list(lambda x: x * 2, 1, 5)
    [1, 2, 4, 8, 16, 32]
    """
    result = [x]
    for _ in range(n):
        x = f(x)
        result.append(x)
    return result


def fold(f: Callable, initial: Any, lst: list) -> Any:
    """
    Mathematica: Fold[f, x0, list]

    Left-fold: f(f(f(x0, a), b), c)

    Example
    -------
    # Mathematica: Fold[Plus, 0, {1, 2, 3, 4}]  → 10
    >>> fold(lambda acc, x: acc + x, 0, [1, 2, 3, 4])
    10
    """
    return functools.reduce(f, lst, initial)


def fold_list(f: Callable, initial: Any, lst: list) -> list:
    """
    Mathematica: FoldList[f, x0, list]

    Returns the intermediate values of Fold.

    Example
    -------
    # Mathematica: FoldList[Plus, 0, {1, 2, 3, 4}]  → {0, 1, 3, 6, 10}
    >>> fold_list(lambda acc, x: acc + x, 0, [1, 2, 3, 4])
    [0, 1, 3, 6, 10]
    """
    return list(itertools.accumulate([initial] + list(lst), f))


def fixed_point_list(f: Callable, x: Any, tol: float = 1e-12, max_iter: int = 10_000) -> list:
    """
    Mathematica: FixedPointList[f, x]

    Returns the list of iterates until convergence.

    Example
    -------
    # Mathematica: FixedPointList[Cos, 1.0]  (Dottie number)
    >>> import math; fp = fixed_point_list(math.cos, 1.0)
    >>> fp[-1]  # ≈ 0.7390851332
    """
    history = [x]
    for _ in range(max_iter):
        x_new = f(x)
        history.append(x_new)
        try:
            if abs(x_new - x) < tol:
                break
        except TypeError:
            if x_new == x:
                break
        x = x_new
    return history


# ---------------------------------------------------------------------------
# List manipulation
# ---------------------------------------------------------------------------

def flatten(lst, depth: int = -1) -> list:
    """
    Mathematica: Flatten[list]  /  Flatten[list, n]

    depth=-1 flattens completely.

    Example
    -------
    # Mathematica: Flatten[{1, {2, 3}, {4, {5, 6}}}]
    >>> flatten([1, [2, 3], [4, [5, 6]]])
    [1, 2, 3, 4, 5, 6]
    """
    def _flat(item, d):
        if isinstance(item, (list, tuple)) and d != 0:
            for sub in item:
                yield from _flat(sub, d - 1)
        else:
            yield item

    return list(_flat(lst, depth))


def mma_transpose(lst: list) -> list:
    """
    Mathematica: Transpose[list]

    Example
    -------
    # Mathematica: Transpose[{{1,2,3},{4,5,6}}]  → {{1,4},{2,5},{3,6}}
    >>> mma_transpose([[1,2,3],[4,5,6]])
    [(1, 4), (2, 5), (3, 6)]
    """
    return list(zip(*lst))


def union(lst: list) -> list:
    """
    Mathematica: Union[list]  — sorted unique elements.

    Example
    -------
    # Mathematica: Union[{3,1,2,1,3,4}]  → {1,2,3,4}
    >>> union([3, 1, 2, 1, 3, 4])
    [1, 2, 3, 4]
    """
    return sorted(set(lst))


def complement(A: list, B: list) -> list:
    """
    Mathematica: Complement[A, B]  — elements in A not in B.

    >>> complement([1,2,3,4,5], [2,4])
    [1, 3, 5]
    """
    b_set = set(B)
    return sorted(x for x in A if x not in b_set)


def intersection(A: list, B: list) -> list:
    """
    Mathematica: Intersection[A, B]

    >>> intersection([1,2,3,4], [2,4,6])
    [2, 4]
    """
    return sorted(set(A) & set(B))


# ---------------------------------------------------------------------------
# String operations — Mathematica: StringMatchQ / StringCases / StringReplace
# ---------------------------------------------------------------------------

def string_match_q(string: str, pattern: str) -> bool:
    """
    Mathematica equivalent: StringMatchQ[string, pattern]

    Uses Python regex full match. Mathematica wildcards:
      _  → .+  (one or more any)
      __ → .*  (zero or more any)
      Use raw regex for precise control.

    Example
    -------
    # Mathematica: StringMatchQ["hello world", ___ ~~ "world"]
    >>> string_match_q("hello world", r".*world")
    True
    """
    return bool(re.fullmatch(pattern, string))


def string_cases(string: str, pattern: str) -> list:
    """
    Mathematica equivalent: StringCases[string, pattern]

    Returns all non-overlapping matches.

    Example
    -------
    # Mathematica: StringCases["one 1 two 2 three 3", DigitCharacter..]
    >>> string_cases("one 1 two 2 three 3", r"\d+")
    ['1', '2', '3']
    """
    return re.findall(pattern, string)


def string_replace(string: str, rules: dict) -> str:
    """
    Mathematica equivalent: StringReplace[string, {"a" -> "b", ...}]

    Example
    -------
    # Mathematica: StringReplace["aabbcc", {"a" -> "x", "b" -> "y"}]
    >>> string_replace("aabbcc", {"a": "x", "b": "y"})
    'xxyyyy...cc'  # 'xxyycc'
    """
    for old, new in rules.items():
        string = string.replace(old, new)
    return string


def string_split(string: str, delimiter: str = r"\s+") -> list:
    """
    Mathematica equivalent: StringSplit[string]  /  StringSplit[string, delim]

    Example
    -------
    # Mathematica: StringSplit["a, b, c", ", "]
    >>> string_split("a, b, c", r",\s*")
    ['a', 'b', 'c']
    """
    return re.split(delimiter, string.strip())
