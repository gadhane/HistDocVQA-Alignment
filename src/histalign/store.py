"""Index logical view/question IDs over a shared physical cache."""
from functools import lru_cache
import numpy as np
from .util import read_jsonl

class Store:
    def __init__(self,cache,index):
        self.cache=cache; self.rows=read_jsonl(index); self.index={(r['id'],r['view'],r['condition'],r['qid']):r for r in self.rows}
        self.read=lru_cache(maxsize=256)(cache.get)
    def get(self,id,view,condition='content',qid=''):
        r=self.index.get((id,view,condition,qid)); return self.read(r['key']) if r else None
    def vector(self,id,view,readout,condition='content',qid=''):
        entry=self.get(id,view,condition,qid); return entry[0].get(readout) if entry else None
    def metadata(self,id,view,condition='content',qid=''):
        entry=self.get(id,view,condition,qid); return entry[1] if entry else {}
    def readouts(self):
        names=set()
        for r in self.rows:
            if r['condition']=='content':
                e=self.read(r['key']); names.update(e[0] if e else [])
                if 'decoder:0:last' in names and any(n.startswith('connector:') for n in names): break
        return sorted(names,key=lambda x:(x.split(':')[0],int(x.split(':')[1]),x.split(':')[2]))
    def paired(self,rows,a,b,ra,rb=None,ca='content',cb='content'):
        X=[]; Y=[]; kept=[]
        for r in rows:
            id,qid=r['id'],r.get('qid',''); x=self.vector(id,a,ra,ca,qid if ca!='content' else ''); y=self.vector(id,b,rb or ra,cb,qid if cb!='content' else '')
            if x is not None and y is not None and np.isfinite(x).all() and np.isfinite(y).all(): X.append(x); Y.append(y); kept.append(r)
        return (np.stack(X),np.stack(Y),kept) if X else (None,None,[])
