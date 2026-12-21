from native_backends.layout import ROOT as ROOT_DIR

ROOT = PARENT = TMP_ROOT = ROOT_DIR / "inputs"
REVISION = "v6-13-add.20261105.1"


def activate():
    from ..v6_13 import core
    core.bootstrap()
    return core, None
