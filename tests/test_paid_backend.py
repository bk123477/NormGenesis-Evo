import io
import json
import urllib.error
import pytest
from normgenesis import backend,budget
from normgenesis.core import connect


def setup_backend(tmp_path,monkeypatch):
    db=connect(tmp_path/'run.sqlite');reserved=[];settled=[];sleeps=[]
    monkeypatch.setenv('TEST_URL','https://openrouter.ai/api/v1');monkeypatch.setenv('TEST_KEY','test-placeholder')
    def reserve(*args):reserved.append(args);return str(len(reserved)),{'prompt':1,'completion':1}
    monkeypatch.setattr(budget,'reserve',reserve);monkeypatch.setattr(budget,'settle',lambda *a:settled.append(a))
    monkeypatch.setattr(backend.time,'sleep',lambda s:sleeps.append(s));monkeypatch.setattr(backend.time,'monotonic',lambda:100)
    monkeypatch.setattr(backend.Backend,'last_request_at',0)
    config=dict(backend='api',model='test',paid_budget=True,temperature=0,max_tokens=10,max_calls=10,base_url_env='TEST_URL',api_key_env='TEST_KEY')
    return backend.Backend(config,db),db,reserved,settled,sleeps


@pytest.mark.parametrize('status',[429,500,502,503,504])
def test_paid_transient_error_retries_with_budget_and_reuses_success(tmp_path,monkeypatch,status):
    client,db,reserved,settled,sleeps=setup_backend(tmp_path,monkeypatch)
    sequence=[urllib.error.HTTPError('https://openrouter.ai',status,'limited',{'Retry-After':'12'},None),
              io.BytesIO(json.dumps({'choices':[{'message':{'content':'{"choice":"A"}'}}],'usage':{'cost':.001}}).encode())]
    sent=[]
    def send(*args,**kwargs):
        sent.append(args[0]);value=sequence.pop(0)
        if isinstance(value,Exception):raise value
        return value
    monkeypatch.setattr(backend.urllib.request,'urlopen',send)
    assert client.call('judge',{},'test')=={'choice':'A'}
    assert backend.Backend(client.config,db).call('judge',{},'test')=={'choice':'A'}
    assert len(sent)==2 and len(reserved)==2 and len(settled)==1
    assert 12 in sleeps and db.execute('select count(*) from calls').fetchone()[0]==1
    db.close()


@pytest.mark.parametrize('code,expected_attempts,error',[(429,6,backend.RateLimited),(500,6,RuntimeError),(504,6,RuntimeError),(401,1,RuntimeError),(402,1,RuntimeError)])
def test_paid_retry_is_bounded_and_preserves_unknown_cost(tmp_path,monkeypatch,code,expected_attempts,error):
    client,db,reserved,settled,_=setup_backend(tmp_path,monkeypatch);sent=[]
    def send(*args,**kwargs):sent.append(1);raise urllib.error.HTTPError('https://openrouter.ai',code,'failure',{},None)
    monkeypatch.setattr(backend.urllib.request,'urlopen',send)
    with pytest.raises(error):client.call('judge',{},'test')
    assert len(sent)==expected_attempts and len(reserved)==expected_attempts and not settled
    assert db.execute('select count(*) from calls').fetchone()[0]==0
    db.close()


def test_retry_after_http_date_and_bad_values(monkeypatch):
    monkeypatch.setattr(backend.time,'time',lambda:0)
    assert backend.retry_delay('Thu, 01 Jan 1970 00:00:45 GMT',0)==45
    assert backend.retry_delay('nan',0)==10
    assert backend.retry_delay('invalid',1)==20


def test_paid_http200_timeout_body_is_not_a_successful_judgment(tmp_path,monkeypatch):
    client,db,reserved,settled,_=setup_backend(tmp_path,monkeypatch)
    sequence=[io.BytesIO(b'{"error":{"code":504,"message":"upstream timeout"}}'),
              io.BytesIO(b'{"choices":[{"message":{"content":"{\\"choice\\":\\"B\\"}"}}],"usage":{"cost":0.001}}')]
    monkeypatch.setattr(backend.urllib.request,'urlopen',lambda *args,**kwargs:sequence.pop(0))
    assert client.call('judge',{},'test')=={'choice':'B'}
    assert len(reserved)==2 and len(settled)==1
    assert db.execute('select count(*) from calls').fetchone()[0]==1
    db.close()
