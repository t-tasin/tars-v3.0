import ast

from tests.repo import SRC, python_files


def test_no_module_defines_the_same_function_or_class_twice():
    # ruff's redefinition rule skips names that start with an underscore, which is where a
    # second copy of a private helper would hide.
    offenders = []
    for path in python_files(SRC):
        seen: set[str] = set()
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                if node.name in seen:
                    offenders.append(f"{path.relative_to(SRC)}: {node.name}")
                seen.add(node.name)
    assert offenders == []
