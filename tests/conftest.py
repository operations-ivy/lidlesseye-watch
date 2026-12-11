"""The collector and the gallery are ConfigMap scripts, not part of the
package: load each once as a module (`collect`, `gallery`) so their tests can
import them. The gallery imports the collector, so it comes second."""

import importlib.util
import sys
from pathlib import Path

_K8S = Path(__file__).resolve().parent.parent / "k8s_config"
for _name, _path in (("collect", _K8S / "collector" / "collect.py"), ("gallery", _K8S / "gallery" / "gallery.py")):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, _path)
        _module = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = _module
        _spec.loader.exec_module(_module)
