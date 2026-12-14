"""Atomic continuation enrollment when an original completion settles."""
from hermes_state_report_obligations import create_report, _load, _save, _REPORT
from gateway.session_authority import admission_row
from gateway.session_results import finish_result
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


def test_settlement_enqueues_explicitly_unreported_redirect(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        assert_enrollment(store)


def assert_enrollment(store):
    db = raw_holder(store)
    seed_session(store, 'parent', 'test')
    epoch = store.runtime.begin_epoch(instance_id='owner')
    identity = '["async_delegation","task-1",""]'
    store.admissions.admit(epoch=epoch, principal_id='automation:route', session_id='parent',
        request_id=identity, payload={'text':'finished', 'local_automation_v1':
        {'identity':identity, 'owner':'parent', 'route':'route'}})
    row = admission_row(store.admissions.claim(epoch=epoch, session_id='parent'))
    report = create_report(db, epoch=epoch, profile_id='default', admission_id=row['admission_id'],
        identity=identity, generation=row['generation'], revision=0)
    def stage(conn):
        value = _load(conn, _REPORT + report['report_id'])
        value.update(redirected=True, explicitly_unreported=True, receipt_admission_id=row['admission_id'])
        _save(conn, _REPORT + report['report_id'], value)
    db._execute_write(stage)
    finish_result(store, epoch=epoch, row=row, response='side', outcome='completed',
                  continuation_gate=lambda: None)
    with db._read_ctx() as conn:
        value = _load(conn, _REPORT + report['report_id'])
    assert value['state'] == 'queued'
    following = store.admissions.list(session_id='parent')
    assert len(following) == 1
    assert following[0].admission_id == value['continuation_admission_id']
    assert following[0].request_id == report['continuation_request_id']
