"""The collector is a ConfigMap script, not part of the package: load it once
as the module `collect` so its tests can `import collect`."""

import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "k8s_config" / "collector" / "collect.py"
if "collect" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("collect", _PATH)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["collect"] = _module
    _spec.loader.exec_module(_module)
