"""Models only predict. Balances, costs and trades belong to the portfolio engine."""

import ast

from src.utils.config import ROOT

FORBIDDEN = ("src.portfolio", "src.execution")


def test_models_do_not_import_the_portfolio_or_execution_layers():
    for path in (ROOT / "src" / "models").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                names = [base, *(f"{base}.{a.name}" for a in node.names)]
            assert not any(n.startswith(FORBIDDEN) for n in names), f"{path}: {names}"
