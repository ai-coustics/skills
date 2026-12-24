# /// script
# requires-python = ">=3.11"
# ///
"""
Check every skill script against the real AIC SDK, which the tests replace with a stub.

Imports each script, then looks up every `aic.<name>` used inside its functions. Runs
with the newest SDK and with the script's own `aic-sdk>=` floor. Needs no license key.
Choose between renamed SDK classes at module level, where the import covers them.

Usage:
  uv run scripts/check_sdk_names.py
"""

import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def missing_names(path: Path, sdk) -> list[str]:
    """Dotted `aic.` names inside the functions of `path` that `sdk` does not have."""
    functions = [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    used = {ast.unparse(n) for f in functions for n in ast.walk(f) if isinstance(n, ast.Attribute)}
    missing = []
    for name in sorted(u for u in used if re.fullmatch(r"aic(\.\w+)+", u)):
        obj = sdk
        for part in name.split(".")[1:]:
            if not hasattr(obj, part):
                missing.append(name)
                break
            obj = getattr(obj, part)
    return missing


def check(path: Path) -> int:
    """Runs inside the script's own environment."""
    import aic_sdk

    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    missing = [n for p in (path, path.parent / "_aic_models.py") if p.is_file() for n in missing_names(p, aic_sdk)]
    if missing:
        print(f"not in this SDK: {', '.join(missing)}")
    return bool(missing)


def main() -> int:
    failed = checked = 0
    for path in sorted(ROOT.glob("skills/*/scripts/*.py")):
        floor = re.search(r"aic-sdk>=([\d.]+)", path.read_text(encoding="utf-8"))
        if not floor:
            continue
        for label, extra in (("newest", ["--upgrade-package", "aic-sdk"]), (floor[1], ["--with", f"aic-sdk=={floor[1]}"])):
            run = subprocess.run(["uv", "run", "--no-project", "--with-requirements", str(path), *extra,
                                  "python", str(Path(__file__).resolve()), str(path)], capture_output=True, text=True)
            checked += 1
            failed += run.returncode != 0
            print(f"{'FAIL' if run.returncode else 'ok'}  {path.relative_to(ROOT)}  aic-sdk {label}")
            if run.returncode:
                print((run.stdout + run.stderr).strip())
    if not checked:
        print("No scripts with an aic-sdk floor found.")
    return bool(failed or not checked)


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1])) if len(sys.argv) > 1 else main())
