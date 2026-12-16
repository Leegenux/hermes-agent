import pytest
import hermes_state_runtime as rt
from hermes_state_report_obligations import create_report
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize('owner_matches',[True,False])
def test_native_absolute_owner_must_match_database_home(tmp_path,owner_matches):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 's', 'test')
        epoch = store.runtime.begin_epoch(instance_id='owner')
        identity='["async_delegation","owner-test",""]'
        store.admissions.admit(epoch=epoch,principal_id='automation:route',session_id='s',request_id=identity,
            payload={'text':'saved','native_text_v1':{'route':'route','source':{'profile':None},
                'automation':{'owner':'s','identity':identity}}})
        row=store.admissions.claim(epoch=epoch,session_id='s')
        db=raw_holder(store)
        owner=str(tmp_path if owner_matches else tmp_path/'other')
        kwargs=dict(epoch=epoch,profile_id=owner,admission_id=row.admission_id,identity=identity,generation=row.generation,revision=0)
        if owner_matches:
            assert create_report(db,**kwargs)['profile_id']==owner
        else:
            with pytest.raises(rt.RuntimeStoreError,match='permission_denied'): create_report(db,**kwargs)
