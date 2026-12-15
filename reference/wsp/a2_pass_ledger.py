"""Outside-editor, locked transaction ledger for successful forward passes.

Incomplete attempts block another pass until explicitly reconciled. A crash
after artifact sealing but before ledger commit can be recovered without
rerunning the model. A failed attempt consumes no pass and is never deleted.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())


class PassLedger:
    def __init__(self, root, contract):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.contract=contract
        assert type(contract['pass_budget']) is int and contract['pass_budget']>0
        with self.lock():
            path=self.root/'contract.json'
            if path.exists():assert json.loads(path.read_text())==contract,'Session contract changed'
            else:write_new(path,contract)

    @contextmanager
    def lock(self):
        with (self.root/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

    def events(self):
        p=self.root/'ledger.jsonl'
        if not p.exists():return []
        data=p.read_bytes()
        if data and not data.endswith(b'\n'):raise RuntimeError('Torn ledger tail requires explicit recovery')
        return [json.loads(x) for x in data.splitlines()]

    def append(self,event):
        with (self.root/'ledger.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'time_ns':time.time_ns(),**event})+'\n');f.flush();os.fsync(f.fileno())

    def state(self):
        attempts={};successes=0
        for row in self.events():
            key=row['attempt']
            if row['event']=='BEGIN':
                assert key not in attempts
                assert row['pass_number']==successes+1
                attempts[key]=dict(row,status='PENDING')
            else:
                assert key in attempts and attempts[key]['status']=='PENDING'
                assert row['event'] in ('COMMIT','FAIL')
                attempts[key]['status']=row['event']
                if row['event']=='COMMIT':successes+=1
        return attempts,successes

    def begin(self,request,validated_contract):
        with self.lock():
            attempts,count=self.state()
            if any(x['status']=='PENDING' for x in attempts.values()):
                raise RuntimeError('Unresolved prior attempt; inspect before retry')
            if self.contract.get('reject_duplicate_requests', False):
                for prior_key, prior in attempts.items():
                    if prior['status'] != 'COMMIT':
                        continue
                    prior_directory = self.root/'attempts'/prior_key
                    prior_request = prior_directory/'request.json'
                    prior_validation = prior_directory/'validation.json'
                    assert sha(prior_request) == prior['request_sha256']
                    assert sha(prior_validation) == prior['validation_sha256']
                    if (json.loads(prior_request.read_text()) == request
                            and json.loads(prior_validation.read_text()) == validated_contract):
                        raise RuntimeError('Identical completed request with unchanged weights')
            if count>=self.contract['pass_budget']:raise RuntimeError('Forward pass budget exhausted')
            key=uuid.uuid4().hex;directory=self.root/'attempts'/key;directory.mkdir(parents=True)
            write_new(directory/'request.json',request)
            write_new(directory/'validation.json',validated_contract)
            self.append({'event':'BEGIN','attempt':key,'pass_number':count+1,
                         'request_sha256':sha(directory/'request.json'),
                         'validation_sha256':sha(directory/'validation.json')})
            return key,directory

    def pending(self,key):
        attempts,_=self.state()
        if key not in attempts or attempts[key]['status']!='PENDING':raise RuntimeError('Attempt is not pending')
        return attempts[key],self.root/'attempts'/key

    def seal(self,key,artifact_directory,verifier):
        """Verifier must check complete request coverage/semantics, not just files."""
        with self.lock():
            entry,directory=self.pending(key)
            assert sha(directory/'request.json')==entry['request_sha256']
            assert sha(directory/'validation.json')==entry['validation_sha256']
            path=Path(artifact_directory).resolve()
            if not path.is_relative_to(directory.resolve()):raise ValueError('Artifacts must be inside attempt')
            request=json.loads((directory/'request.json').read_text())
            validation=verifier(path,request)
            if validation.get('status')!='PASS':raise RuntimeError('Artifact semantic validation failed')
            files={}
            for p in sorted(path.rglob('*')):
                if p.is_symlink():raise ValueError('Symlink artifact')
                if p.is_file():files[p.relative_to(directory).as_posix()]=sha(p)
            if not files:raise RuntimeError('Empty artifact set')
            write_new(directory/'SEALED.json',{'request_sha256':entry['request_sha256'],
                'validation_sha256':entry['validation_sha256'],'files':files,'verification':validation})

    def commit(self,key):
        with self.lock():
            attempts,count=self.state()
            if key in attempts and attempts[key]['status']=='COMMIT':return 'ALREADY_COMMITTED'
            entry,directory=self.pending(key)
            seal=json.loads((directory/'SEALED.json').read_text())
            assert seal['request_sha256']==entry['request_sha256']==sha(directory/'request.json')
            assert seal['validation_sha256']==entry['validation_sha256']==sha(directory/'validation.json')
            assert seal['verification']['status']=='PASS' and seal['files']
            for relative,expected in seal['files'].items():
                path=directory/relative
                if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError('Artifact escaped attempt')
                assert sha(path)==expected,'Artifact changed after sealing'
            assert count<self.contract['pass_budget'] and entry['pass_number']==count+1
            self.append({'event':'COMMIT','attempt':key,'pass_number':count+1,'seal_sha256':sha(directory/'SEALED.json')})
            return 'COMMITTED'

    def fail(self,key,reason):
        if not isinstance(reason,str) or not reason.strip():raise ValueError('Failure reason required')
        with self.lock():
            self.pending(key)
            self.append({'event':'FAIL','attempt':key,'reason':reason})
