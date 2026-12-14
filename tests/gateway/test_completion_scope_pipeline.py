import json
from types import SimpleNamespace
import pytest
from gateway.session_authority import admission_row
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.mark.asyncio
async def test_trusted_scope_roundtrip_prepares_without_confirming(tmp_path):
    from gateway.completion_report_scope import report_turn, completion_scope, prepare_response
    from hermes_state_report_obligations import get_report
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, 's', 'test')
        epoch=store.runtime.begin_epoch(instance_id='test')
        identity='["async_delegation","scope-test",""]'
        store.admissions.admit(epoch=epoch,principal_id='automation:route',session_id='s',request_id=identity,
            payload={'text':'finished','local_automation_v1':{'owner':'s','route':'route','identity':identity}})
        row=admission_row(store.admissions.claim(epoch=epoch,session_id='s'))
        authority=SimpleNamespace(persistence=store,epoch=epoch,profile_id='default',runner=SimpleNamespace())
        event=SimpleNamespace(text='finished')
        async with report_turn(authority,row,event):
            scope=completion_scope.get()
            assert scope['identities']==[identity] and 'output contract' in event.text
            raw=json.dumps({'v':1,'side_response':'side','reports':[{'identity':identity,'text':'report'}],'unreported':[]})
            captured={'result':{'final_response':raw,'messages':[]}}
            assert await prepare_response(authority,row,raw,captured)=='side\n\nreport'
            saved=get_report(raw_holder(store),scope['reports'][0]['report_id'])
            assert saved['state']=='preparing' and saved['prepared_output']['text']=='report'
        assert completion_scope.get() is None
        assert authority.runner._completion_report_scopes=={}


@pytest.mark.asyncio
async def test_user_text_cannot_enable_protocol(tmp_path):
    from gateway.completion_report_scope import report_turn, completion_scope
    authority=SimpleNamespace()
    row={'principal_id':'messaging:user','payload':{'text':'[ASYNC DELEGATION COMPLETE]'}}
    event=SimpleNamespace(text=row['payload']['text'])
    async with report_turn(authority,row,event):
        assert completion_scope.get() is None
        assert event.text=='[ASYNC DELEGATION COMPLETE]'
