"""Content-addressed feature/answer cache and extraction planner."""
from pathlib import Path
import io
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from PIL import Image
from .data import image, text
from .util import atomic, canonical, digest, filehash, LOG, write_jsonl
from .models import load_model, PROMPT_VERSION

# Spec fields that choose where a job runs, not what it computes. Excluded from
# cache keys and run IDs so parallel workers on different GPUs share one cache.
RUNTIME_ONLY=('device',)

def identity(spec): return {k:v for k,v in spec.items() if k not in RUNTIME_ONLY}

@lru_cache(maxsize=16384)
def fingerprint(path,size,mtime): return filehash(path)

def view_identity(v):
    if v is None: return None
    if v['kind']=='text': return v
    p=Path(v['value']); st=p.stat(); return {'kind':'image','sha256':fingerprint(str(p),st.st_size,st.st_mtime_ns)}

def controls(v,folder,seed):
    if v['kind']=='text': return text(v['value'].replace('\n','\n\n')),None,None
    p=Path(v['value']); name=digest([view_identity(v),seed])[:20]; folder.mkdir(parents=True,exist_ok=True)
    im=Image.open(p).convert('RGB'); a=folder/(name+'-jpeg.jpg'); b=folder/(name+'-noise.png'); c=folder/(name+'-blank.png')
    if not a.exists(): im.save(a,quality=90)
    if not b.exists():
        rng=np.random.default_rng(int(name[:8],16)^seed); Image.fromarray(rng.integers(0,256,(im.height,im.width,3),dtype=np.uint8)).save(b)
    if not c.exists(): Image.new('RGB',im.size,'white').save(c)
    return image(a),image(b),image(c)

class Cache:
    def __init__(self,root): self.root=Path(root)
    def key(self,spec,v,q):
        # Model identity (resolved revision, dtype, budgets) + prompt/mask version + image bytes + question.
        return digest({'version':5,'model':identity(spec),'prompt':PROMPT_VERSION,'view':view_identity(v),'question':q})
    def path(self,key): return self.root/key[:2]/(key+'.npz')
    def get(self,key):
        p=self.path(key)
        if not p.exists(): return None
        with np.load(p,allow_pickle=False) as f:
            meta=json.loads(str(f['__meta__'])); return {k:f[k] for k in f.files if k!='__meta__'},meta
    def member(self,key,name):
        # One readout only; uncompressed npz members are read individually.
        p=self.path(key)
        if not p.exists(): return None
        with np.load(p,allow_pickle=False) as f: return f[name] if name in f.files else None
    def members(self,key):
        p=self.path(key)
        if not p.exists(): return []
        with np.load(p,allow_pickle=False) as f: return [n for n in f.files if n!='__meta__']
    def meta(self,key):
        # npz members load lazily: read metadata without decompressing feature arrays.
        p=self.path(key)
        if not p.exists(): return None
        with np.load(p,allow_pickle=False) as f: return json.loads(str(f['__meta__']))
    def put(self,key,z,meta):
        b=io.BytesIO(); np.savez(b,**z,__meta__=np.array(canonical(meta))); atomic(self.path(key),b.getvalue())

def plan(rows,exps,root,seed):
    """Logical request index: identical physical requests are deduplicated by Cache.key.
    E3 mismatched control uses different content but exactly the original question.
    """
    root=Path(root); out=[]; rng=np.random.default_rng(seed)
    def add(r,viewname,v,condition='content',q=None,qid='',generate=False,**extra):
        out.append(dict(id=r['id'],source=r['source'],split=r['split'],view=viewname,condition=condition,qid=qid,input=v,question=q,generate=generate,**extra))
    # Within split, choose a different source (prefer shared task via per-question pool below).
    for r in rows:
        for name,v in r['views'].items():
            add(r,name,v)
            if 'E0' in exps:
                plus,noise,blank=controls(v,root/'controls',seed)
                add(r,name,plus,'benign')
                if noise: add(r,name,noise,'noise'); add(r,name,blank,'blank')
        if set(exps)&{'E3','E4','E6'}:
            for q in r['questions']:
                if not q['answers']: continue
                for name,v in r['views'].items():
                    add(r,name,v,'qa',q['text'],q['id'],bool({'E4','E6'}&set(exps)))
                    if 'E3' in exps:
                        pool=[s for s in rows if s['split']==r['split'] and s['source']!=r['source'] and name in s['views']]
                        if pool:
                            s=pool[int(rng.integers(len(pool)))]; add(r,name,s['views'][name],'mismatch',q['text'],q['id'],mismatch_id=s['id'])
                            # Separate baseline with exactly the same mismatched content.
                            add(r,name,s['views'][name],'mismatch_content',qid=q['id'],mismatch_id=s['id'])
                            candidates=[p for p in s['questions'] if p.get('task')==q.get('task') and p['text']!=q['text']] or [p for p in s['questions'] if p['text']!=q['text']]
                            if candidates: add(r,name,v,'shuffled_question',candidates[0]['text'],q['id'])
                        if q.get('paraphrase'): add(r,name,v,'paraphrase',q['paraphrase'],q['id'])
                if set(exps)&{'E3','E4'}: add(r,'question',None,'question_only',q['text'],q['id'],'E4' in exps)
                if 'E6' in exps:
                    for n,key in [('operation','operation'),('program','program'),('evidence','evidence'),('rationale','rationale')]:
                        if q.get(key): add(r,n,text(canonical(q[key])),'reason',qid=q['id'])
                    add(r,'qa_reference',text(canonical({'question':q['text'],'answers':q['answers']})),'reason',qid=q['id'])
        if 'E7' in exps and r.get('perturbation'):
            p=r['perturbation']
            for n,v in p['views'].items(): add(r,n,v,'edit',p['question'],'edit',True)
    return out

def extract(spec,requests,cache,index_path,cache_only=False,model=None):
    backend=spec['backend']; encoder=backend.endswith('_encoder')
    if encoder: requests=[r for r in requests if r['condition']=='content' and r['input'] and r['input']['kind']==('image' if backend=='vision_encoder' else 'text')]
    # Merge physical requests first, retaining the strongest generation requirement.
    physical={}; logical=[]
    for r in requests:
        key=cache.key(spec,r['input'],r['question']); logical.append({**r,'key':key}); old=physical.get(key)
        if old is None or r['generate']: physical[key]=r
    errors=[]; successes=set()
    for i,(key,r) in enumerate(physical.items(),1):
        meta=cache.meta(key)
        if meta is not None and (not r['generate'] or meta.get('answer') is not None): successes.add(key); continue
        if cache_only: continue
        if model is None: model=load_model(spec)
        try:
            if meta is not None and r['generate'] and hasattr(model,'generate_only'):
                # Features cached without an answer: generate only, keep the arrays.
                z=cache.get(key)[0]; m={**meta,**model.generate_only(r['input'],r['question'])}
            else:z,m=model.extract(r['input'],r['question'],r['generate'])
            cache.put(key,z,m); successes.add(key)
        except Exception as e:
            LOG.error('%s %s %s: %s',spec['name'],r['id'],r['condition'],e); errors.append({'key':key,'error':str(e)})
            if 'out of memory' in str(e).lower():
                import torch
                torch.cuda.empty_cache()
        if i%50==0: LOG.info('%s extraction %d/%d',spec['name'],i,len(physical))
    index_path=Path(index_path); write_jsonl(index_path,[r for r in logical if r['key'] in successes]); write_jsonl(index_path.with_suffix('.errors.jsonl'),errors)
    summarize(logical,successes,{e['key'] for e in errors},cache).to_csv(index_path.with_suffix('.summary.csv'),index=False)
    LOG.info('%s: %d/%d unique requests available',spec['name'],len(successes),len(physical))
    return model

def summarize(logical,successes,failed,cache):
    """Coverage per view x condition: why populations shrink, plus token and resolution budgets.
    'missing' = not extracted (cache-only run); empty masks mean a pooled readout is absent.
    """
    metas={k:cache.meta(k) for k in successes}; rows=[]
    for r in logical:
        m=metas.get(r['key']) or {}; masks=m.get('mask_counts',{}); sizes=m.get('image_size') or []
        rows.append({'view':r['view'],'condition':r['condition'],'ok':r['key'] in successes,'failed':r['key'] in failed,
                     'empty_content':bool(m) and r['input'] is not None and masks.get('content',1)==0,
                     'empty_question':bool(m) and bool(r['question']) and masks.get('question',1)==0,
                     'truncated':bool(m.get('answer_may_be_truncated')),'tokens':m.get('tokens'),
                     'pixels':sum(w*h for w,h in sizes) or None})
    if not rows: return pd.DataFrame()
    g=pd.DataFrame(rows).groupby(['view','condition'])
    out=g.agg(requests=('ok','size'),ok=('ok','sum'),failed=('failed','sum'),empty_content=('empty_content','sum'),
              empty_question=('empty_question','sum'),truncated=('truncated','sum'),tokens_mean=('tokens','mean'),
              tokens_max=('tokens','max'),pixels_mean=('pixels','mean')).reset_index()
    out['missing']=out.requests-out.ok-out.failed
    return out
