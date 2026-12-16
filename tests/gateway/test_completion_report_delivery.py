"""Prepared reports become confirmed only on an exact ledgered response ACK."""
import hashlib
import pytest
import hermes_state_runtime as rt
import hermes_state_report_obligations as ro
from gateway import delivery_ledger as ledger
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    scope = profile_scope(home=tmp_path)
    with open_persistence(scope) as store:
        seed_session(store, 's', 'test')
        db = raw_holder(store)
        epoch = store.runtime.begin_epoch(instance_id='owner')
        identity = '["async_delegation","delivery-test",""]'
        store.admissions.admit(epoch=epoch, principal_id='automation:route', session_id='s', request_id=identity,
            payload={'text': 'saved', 'local_automation_v1': {'identity': identity, 'owner': 's', 'route': 'route'}})
        row = store.admissions.claim(epoch=epoch, session_id='s')
        report = ro.create_report(db, epoch=epoch, profile_id='default', admission_id=row.admission_id,
                                  identity=identity, generation=row.generation, revision=0)

        def stage(conn):
            digest = hashlib.sha256(b'report').hexdigest()
            report.update(state='preparing', receipt_admission_id=row.admission_id,
                          prepared_output={'text': 'report', 'sha256': digest}, prepared_response_sha256=digest)
            ro._save(conn, ro._REPORT + report['report_id'], report)

        db._execute_write(stage)
        store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation,
                                outcome='completed')
        monkeypatch.setattr(ledger, '_scope', lambda: scope)
        yield db, epoch, {'admission_id': row.admission_id}, report


def record_bound_report(db, epoch, row, report, response='report'):
    from gateway.completion_report_delivery import bind_report_delivery

    def bind(conn):
        bind_report_delivery(db, epoch=epoch, admission_id=row['admission_id'], report_ids=[report['report_id']],
                             obligation_id='oid', response=response, _conn=conn)

    ledger.record_obligation(obligation_id='oid', session_key='route', platform='discord', chat_id='42',
                             thread_id=None, content='report', _bind_on_conn=bind)


def test_only_exact_ledger_ack_confirms(prepared):
    db,epoch,row,report=prepared
    record_bound_report(db, epoch, row, report)
    assert ro.get_report(db,report['report_id'])['state']=='preparing'
    ledger.mark_delivered('oid')
    assert ro.get_report(db,report['report_id'])['state']=='confirmed'


def test_failed_then_cancelled_ack_never_confirms(prepared):
    db,epoch,row,report=prepared
    record_bound_report(db, epoch, row, report)
    ledger.mark_failed('oid','outage')
    assert ro.get_report(db,report['report_id'])['state']=='preparing'
    ro.cancel_reports(db,epoch=epoch,profile_id='default',session_id='s',control_id='stop')
    ledger.mark_delivered('oid')
    assert ro.get_report(db,report['report_id'])['state']=='unknown'


def test_wrong_response_cannot_bind(prepared):
    db,epoch,row,report=prepared
    with pytest.raises(rt.RuntimeStoreError):
        record_bound_report(db, epoch, row, report, response='different')
    assert ro.get_report(db,report['report_id']).get('delivery_obligation_id') is None
    with db._read_ctx() as conn:
        assert conn.execute("SELECT 1 FROM delivery_obligations WHERE obligation_id='oid'").fetchone() is None
