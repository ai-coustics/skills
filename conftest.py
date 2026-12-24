"""
Stub the heavy runtime packages before any test imports a skill script.
CI installs only pytest, numpy and pyyaml; the AIC SDK needs a license key and a
model download, so tests exercise the pure-Python parts of each script.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_STUBS = [
    "aic_sdk",
    "soundfile",
    "tqdm",
]
_SKILLS_DIR = Path(__file__).parent / "skills"

_stubbed = []
for _mod in _STUBS:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()
        _stubbed.append(_mod)


@pytest.fixture(autouse=True)
def fresh_stubs(monkeypatch):
    """Give every test new stubs, so tests can monkeypatch them without affecting each other.

    Since pytest 9.2, undoing a monkeypatch on a MagicMock deletes the attribute for
    good, so patching a shared stub would break later tests that use the same attribute.
    """
    old_to_new = {}
    for name in _stubbed:
        new = MagicMock()
        old_to_new[id(sys.modules[name])] = new
        monkeypatch.setitem(sys.modules, name, new)
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path or not Path(path).is_relative_to(_SKILLS_DIR):
            continue
        for attr, value in list(vars(module).items()):
            if id(value) in old_to_new:
                monkeypatch.setattr(module, attr, old_to_new[id(value)])
