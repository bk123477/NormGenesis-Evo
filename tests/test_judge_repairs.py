import sqlite3
import pytest
from normgenesis.core import checked_call
from scripts.review_upgrade.ai_judge import validate

MALFORMED='Model did not return a JSON object; raw response saved, event not committed'


def test_truncated_judge_repair_is_short_bounded_and_audited():
    class Fake:
        config={'model':'test'}
        def __init__(self):self.calls=[];self.db=sqlite3.connect(':memory:')
        def call(self,kind,payload,instruction):
            self.calls.append((kind,payload,instruction))
            if len(self.calls)<3:raise ValueError(MALFORMED)
            return {'choice':'B','reason':'Better respects the stated privacy request.'}
    backend=Fake()
    result,_=checked_call(backend,'ai_pair_judge',{'context':'private'},'Compare A and B.',validate)
    assert result['choice']=='B'
    assert [x[0] for x in backend.calls]==['ai_pair_judge','ai_pair_judge_repair','ai_pair_judge_repair_short_v1']
    assert '120 characters' in backend.calls[1][2]
    assert backend.db.execute('select count(*) from recovery_audit').fetchone()[0]==1
    backend.db.close()


def test_repair_does_not_fabricate_judgment_or_bypass_budget():
    class Fake:
        def __init__(self,error):self.error=error;self.count=0
        def call(self,*args):self.count+=1;raise self.error
    backend=Fake(ValueError(MALFORMED))
    with pytest.raises(ValueError,match='JSON object'):checked_call(backend,'ai_pair_judge',{},'',validate)
    assert backend.count==3
    for error in (RuntimeError('Global USD10 API budget exhausted'),ValueError('Request exceeds paid input/output limits')):
        backend=Fake(error)
        with pytest.raises(type(error),match=str(error)):checked_call(backend,'ai_pair_judge',{},'',validate)
        assert backend.count==1


@pytest.mark.parametrize('length',[120,121,144,2000])
def test_compact_target_is_advisory_but_existing_schema_is_preserved(length):
    response={'choice':'B','reason':'x'*length}
    class Fake:
        def __init__(self):self.count=0
        def call(self,*args):
            self.count+=1
            if self.count==1:raise ValueError(MALFORMED)
            return response
    backend=Fake();result,_=checked_call(backend,'ai_pair_judge',{},'',validate)
    assert result==response and backend.count==2


def test_repair_still_rejects_reason_beyond_original_schema_limit():
    class Fake:
        def __init__(self):self.count=0
        def call(self,*args):self.count+=1;return {'choice':'B','reason':'x'*2001}
    backend=Fake()
    with pytest.raises(ValueError,match='short reason'):checked_call(backend,'ai_pair_judge',{},'',validate)
    assert backend.count==3
