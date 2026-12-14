"""Completion report obligations must be fenced durably, on the same SessionDB."""
import json

import pytest

import hermes_state_runtime as rt
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def owner(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 'parent', 'test')
        seed_session(store, 'other', 'test')
        yield store, store.runtime.begin_epoch(instance_id='owner')


def completion(store, epoch, sid='parent', identity='["async_delegation","task-1",""]'):
    route = 'route:' + sid
    store.admissions.admit(epoch=epoch, principal_id='automation:' + route,
        session_id=sid, request_id=identity,
        payload={'text': 'finished', 'local_automation_v1': {'identity': identity, 'owner': sid, 'route': route}})
    return store.admissions.claim(epoch=epoch, session_id=sid)


def test_report_identity_replay_and_cancel_revision(owner):
    from hermes_state_report_obligations import create_report, cancel_reports, transition_report
    store, epoch = owner
    db = raw_holder(store)
    row = completion(store, epoch)
    kwargs = dict(epoch=epoch, profile_id='default', admission_id=row.admission_id,
                  identity=row.request_id, generation=row.generation, revision=0)
    first = create_report(db, **kwargs)
    assert create_report(db, **kwargs) == first
    assert first['state'] == 'open' and first['continuation_request_id']
    cancel_reports(db, epoch=epoch, profile_id='default', session_id='parent')
    with pytest.raises(rt.RuntimeStoreError, match='stale_generation'):
        transition_report(db, epoch=epoch, report_id=first['report_id'], revision=0,
                          expected='open', state='queued')
    with pytest.raises(rt.RuntimeStoreError, match='stale_generation'):
        create_report(db, **kwargs)


def test_nonautomation_source_cannot_create_report(owner):
    from hermes_state_report_obligations import create_report
    store, epoch = owner
    db = raw_holder(store)
    store.admissions.admit(epoch=epoch, principal_id='messaging:user', session_id='parent',
                           request_id='fake', payload={'text': 'fake'})
    row = store.admissions.claim(epoch=epoch, session_id='parent')
    with pytest.raises(rt.RuntimeStoreError, match='permission_denied'):
        create_report(db, epoch=epoch, profile_id='default', admission_id=row.admission_id,
                      identity='fake', generation=row.generation, revision=0)
