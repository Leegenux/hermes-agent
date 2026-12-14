"""Adopting a generation must not prevent cleaning up a redirected Windows TEMP."""
from pathlib import Path
import tempfile

import pytest
from tests.hermes_cli.plugin_worker_support import (
    boot as boot, isolated_python as isolated_python, plugin_world as plugin_world, publish_plugins)  # noqa: PLC0414

pytestmark = pytest.mark.platforms('windows')


@pytest.fixture(autouse=True)
def junction_tmp(monkeypatch):
    import _winapi

    with tempfile.TemporaryDirectory(prefix='jr-') as parent:
        root = Path(parent)
        (root / 'real').mkdir()
        _winapi.CreateJunction(str(root / 'real'), str(root / 'link'))
        monkeypatch.setattr(tempfile, 'tempdir', str(root / 'link'))
        yield


def test_adoption_under_junction(plugin_world, boot):
    from pm.environments_adopt import adopt_selected

    first = publish_plugins(plugin_world, {'base': ['plugin-proof-dep==1.0']})
    boot(first)
    publish_plugins(plugin_world, {'base': ['plugin-proof-dep==1.0'], 'adds': ['plugin-proof-other']})
    assert adopt_selected(plugin_world.core)
