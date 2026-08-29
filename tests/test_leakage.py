"""Runs the M7 AST audit as a test and checks the frozen config invariants."""
import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("m7_audit", ROOT / "scripts" / "audit_experiment.py")
_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_audit)


def test_seen_unseen_config_disjoint():
    cfg = yaml.safe_load(open(ROOT / "configs" / "milestone7.yaml"))
    seen = set(cfg["shifts"]["seen"])
    unseen = set(cfg["shifts"]["unseen"])
    assert seen.isdisjoint(unseen)
    assert seen == {"gaussian_noise", "rotation", "blur"}
    assert unseen == {"contrast", "occlusion"}


def test_audit_passes_structurally():
    try:
        _audit.main()
    except SystemExit as e:
        assert e.code == 0, "M7 structural audit failed"


def test_pool_builder_helpers_are_ast_clean():
    p = ROOT / "scripts" / "build_pool.py"
    used = _audit.imported_and_called(p)
    for lf in _audit.LOCKED_LOADERS:
        assert lf not in used
