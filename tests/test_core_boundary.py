import ast
from pathlib import Path


def test_core_has_no_streamlit_imports():
    core = Path(__file__).resolve().parents[1] / "src" / "streetchange"
    violations = []
    sources = sorted(core.rglob("*.py"))
    assert sources, "Expected Python source files in the core package"
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module or ""]
            else:
                continue
            if any(module.split(".")[0] == "streamlit" for module in modules):
                violations.append(f"{source.relative_to(core)}:{node.lineno}")
    assert not violations, f"Streamlit imports in the core package: {violations}"
