"""Archived records may be restored offline only, including malformed markers."""
import json

import pytest


@pytest.mark.parametrize('marker', [True, False, None])
def test_archive_cannot_enter_ordinary_approval(marker):
    from tools.memory_tool import apply_memory_pending
    from tools.skill_manager_tool import apply_skill_pending

    payload = {'action': 'capacity_backup', '_native_capacity_draft': marker}
    for result in (apply_memory_pending(payload, None), json.loads(apply_skill_pending(payload))):
        assert result['success'] is False
        assert 'capacity draft' in result['error'].lower()
