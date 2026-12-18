"""RNG policy: no legacy ``numpy.random`` module-level state anywhere in src.

Every stochastic step must draw from an explicit ``numpy.random.Generator``
that descends from the run's seed (see ``rng.py``), so that the same seed
gives a bit-identical model.  The legacy module-level API (``np.random.seed``,
``rand``, ``randn``, ``random``, ``uniform``, ``choice``, ``shuffle``,
``RandomState`` ...) draws from hidden global state, which makes results depend
on call order and on anything else that touched it -- invisible to the seed.

An AST scan (not a grep) so that aliases are resolved: ``import numpy as np``,
``import numpy``, ``import numpy.random as npr``, ``from numpy import random``
and ``from numpy.random import ...`` are all followed.  Allowed names are the
explicit-state constructors only: ``Generator``, ``default_rng``,
``SeedSequence``, ``PCG64`` and ``BitGenerator`` (the last for type annotations).
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "grainsmith"

ALLOWED = {"Generator", "default_rng", "SeedSequence", "PCG64", "BitGenerator"}


def _numpy_random_misuse(source: str, filename: str = "<src>") -> list[str]:
    """Return 'file:line: description' for every legacy numpy.random use."""
    tree = ast.parse(source, filename=filename)
    np_names: set[str] = set()       # names bound to the numpy package
    nprandom_names: set[str] = set()  # names bound to the numpy.random module
    bad: list[str] = []

    def flag(node: ast.AST, what: str) -> None:
        bad.append(f"{filename}:{node.lineno}: {what}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "numpy":
                    np_names.add(a.asname or "numpy")
                elif a.name == "numpy.random":
                    if a.asname:
                        nprandom_names.add(a.asname)
                    else:
                        np_names.add("numpy")   # `import numpy.random` binds `numpy`
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            if node.module == "numpy":
                for a in node.names:
                    if a.name == "random":
                        nprandom_names.add(a.asname or "random")
            elif node.module == "numpy.random":
                for a in node.names:
                    if a.name not in ALLOWED:
                        flag(node, f"from numpy.random import {a.name}")

    def resolves_to_nprandom(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in nprandom_names
        return (isinstance(expr, ast.Attribute) and expr.attr == "random"
                and isinstance(expr.value, ast.Name)
                and expr.value.id in np_names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and resolves_to_nprandom(node.value):
            if node.attr not in ALLOWED:
                flag(node, f"numpy.random.{node.attr}")
    return bad


def _source_files() -> list[Path]:
    files = sorted(SRC.rglob("*.py"))
    assert len(files) > 50, "scan found suspiciously few source files"
    return files


def test_no_legacy_numpy_random_in_src():
    offences: list[str] = []
    for path in _source_files():
        rel = str(path.relative_to(SRC.parent))
        offences += _numpy_random_misuse(path.read_text(encoding="utf-8"), rel)
    assert not offences, (
        "legacy numpy.random module-level API used (draw from an explicit "
        "numpy.random.Generator instead):\n  " + "\n  ".join(offences))


# --- the scanner itself must catch what it claims to catch ------------------

@pytest.mark.parametrize("snippet", [
    "import numpy as np\nnp.random.seed(1)",
    "import numpy as np\nx = np.random.rand(3)",
    "import numpy as np\nx = np.random.randn(3)",
    "import numpy as np\nx = np.random.random(3)",
    "import numpy as np\nx = np.random.random_sample(3)",
    "import numpy as np\nx = np.random.normal(0, 1)",
    "import numpy as np\nx = np.random.uniform()",
    "import numpy as np\nx = np.random.choice([1, 2])",
    "import numpy as np\nnp.random.shuffle(a)",
    "import numpy as np\nx = np.random.permutation(5)",
    "import numpy as np\nx = np.random.randint(5)",
    "import numpy as np\nrs = np.random.RandomState(0)",
    "import numpy\nnumpy.random.seed(0)",
    "import numpy.random as npr\nnpr.rand(2)",
    "from numpy import random\nrandom.seed(0)",
    "from numpy import random as r\nr.randint(3)",
    "from numpy.random import rand",
    "from numpy.random import seed, RandomState",
    "import numpy.random\nnumpy.random.shuffle(a)",
])
def test_scanner_flags_legacy_calls(snippet):
    assert _numpy_random_misuse(snippet), snippet


@pytest.mark.parametrize("snippet", [
    "import numpy as np\ng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(3)))",
    "import numpy as np\ng = np.random.default_rng(3)",
    "import numpy as np\ndef f(rng: np.random.Generator): return rng.random()",
    "import numpy as np\nb: np.random.BitGenerator",
    "from numpy.random import Generator, PCG64, SeedSequence, default_rng, BitGenerator",
    "import random\nx = random.random()",          # stdlib random is out of scope
    "class A:\n    random = 1\nA.random",
])
def test_scanner_accepts_explicit_generators(snippet):
    assert not _numpy_random_misuse(snippet), snippet
