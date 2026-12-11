"""The collector and the gallery are ConfigMap scripts, not part of the
package: load each once as a module (`collect`, `gallery`) so their tests can
import them."""

import importlib.util
import sys
from pathlib import Path

_K8S = Path(__file__).resolve().parent.parent / "k8s_config"
_SCRIPTS = {
    "collect": _K8S / "collector" / "collect.py",
    "gallery": _K8S / "gallery" / "gallery.py",  # imports collect, so it stays second
}


def _load(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


for _name, _path in _SCRIPTS.items():
    _load(_name, _path)
