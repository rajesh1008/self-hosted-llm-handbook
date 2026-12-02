"""Separate candidate model-lock preparation from read-only verification.
Network target NOT EXECUTED. Candidate hashes are not approval or licence evidence.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path, PurePosixPath


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def validate(lock):
    if lock.get('schema')!='shlh.models.lock/1' or not isinstance(lock.get('models'),list) or not lock['models']:
        raise ValueError('missing model lock')
    ids=set()
    for m in lock['models']:
        if not isinstance(m,dict) or not isinstance(m.get('id'),str) or not m['id'] or m['id'] in ids:
            raise ValueError('invalid or duplicate model id')
        ids.add(m['id'])
        if not isinstance(m.get('repo'),str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',m['repo']):
            raise ValueError('invalid repository')
        if not isinstance(m.get('revision'),str) or not re.fullmatch('[0-9a-f]{40}',m['revision']):
            raise ValueError('full commit required')
        if not isinstance(m.get('files'),dict) or not m['files']:
            raise ValueError('empty file manifest')
        for name, h in m['files'].items():
            path=PurePosixPath(name)
            if not name or name.startswith('/') or '\\' in name or '..' in path.parts or str(path)!=name or name=='.':
                raise ValueError('unsafe file name')
            if not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h):
                raise ValueError('complete SHA256 required')


def verify(lock, fetch):
    """No mutation or trust-on-first-use. Fetch callback is invoked after full manifest validation."""
    validate(lock)
    for m in lock['models']:
        for name,want in m['files'].items():
            if sha256(fetch(m['repo'],name,m['revision']))!=want:
                raise ValueError(f"digest mismatch: {m['id']}/{name}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--lock',required=True); ap.add_argument('--pin'); ap.add_argument('--id')
    ap.add_argument('--candidate',help='NEW file for review; never overwrite approved lock')
    ap.add_argument('--download',action='store_true');a=ap.parse_args()
    if bool(a.pin)==bool(a.download):ap.error('choose exactly one of --pin or --download')
    try:
        if a.pin:
            if not a.candidate or Path(a.candidate).resolve()==Path(a.lock).resolve() or Path(a.candidate).exists():
                raise ValueError('new separate candidate path required')
            from huggingface_hub import HfApi,hf_hub_download
            info=HfApi().model_info(a.pin,revision='main',files_metadata=True)
            rev=info.sha
            if not isinstance(rev,str) or not re.fullmatch('[0-9a-f]{40}',rev):raise ValueError('invalid resolved commit')
            files={}
            for s in info.siblings:
                p=hf_hub_download(a.pin,s.rfilename,revision=rev);got=sha256(p)
                if s.lfs and s.lfs.sha256 and s.lfs.sha256!=got:raise ValueError('upstream hash mismatch')
                files[s.rfilename]=got
            lock=json.loads(Path(a.lock).read_text())
            entry={'id':a.id or a.pin,'repo':a.pin,'revision':rev,'files':files,'approval':'CANDIDATE_REVIEW_REQUIRED'}
            candidate={'schema':'shlh.models.lock/1','models':[m for m in lock['models'] if m['id']!=entry['id']]+[entry]}
            validate(candidate)
            with open(a.candidate,'x') as f:json.dump(candidate,f,indent=2)
            print('Candidate created; compare config, licence, complete tree and approval before promotion.')
        else:
            lock=json.loads(Path(a.lock).read_text());validate(lock)
            if any(m.get('approval')=='CANDIDATE_REVIEW_REQUIRED' for m in lock['models']):
                raise ValueError('candidate not promoted')
            from huggingface_hub import hf_hub_download
            verify(lock,lambda repo,name,rev:hf_hub_download(repo,name,revision=rev))
            print('All listed files match; unlisted files and execution are outside this check.')
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(f'model lock refused: {exc}',file=sys.stderr);return 1
    return 0

if __name__=='__main__':sys.exit(main())
