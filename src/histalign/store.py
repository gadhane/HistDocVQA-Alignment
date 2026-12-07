"""Index logical view/question IDs over a shared physical cache."""
from functools import lru_cache
import numpy as np
from .util import read_jsonl

class Store:
    def __init__(self,cache,index):
        self.cache=cache; self.rows=read_jsonl(index); self.index={(r['id'],r['view'],r['condition'],r['qid']):r['key'] for r in self.rows}
        # Cache single (entry, readout) vectors, not whole entries: analyses sweep one readout
        # across all samples, so this keeps the working set hot without loading every layer.
        self._vector=lru_cache(maxsize=1<<16)(cache.member); self._meta=lru_cache(maxsize=1<<16)(cache.meta)
    def vector(self,id,view,readout,condition='content',qid=''):
        key=self.index.get((id,view,condition,qid)); return self._vector(key,readout) if key else None
    def metadata(self,id,view,condition='content',qid=''):
        key=self.index.get((id,view,condition,qid)); return (self._meta(key) or {}) if key else {}
    def readouts(self):
        # All conditions: question-pooled readouts exist only for question-conditioned inputs.
        names=set().union(*(self.cache.members(k) for k in set(self.index.values())))
        return sorted(names,key=lambda x:(x.split(':')[0],int(x.split(':')[1]),x.split(':')[2]))
    def paired(self,rows,a,b,ra,rb=None,ca='content',cb='content'):
        X=[]; Y=[]; kept=[]
        for r in rows:
            id,qid=r['id'],r.get('qid',''); x=self.vector(id,a,ra,ca,qid if ca!='content' else ''); y=self.vector(id,b,rb or ra,cb,qid if cb!='content' else '')
            if x is not None and y is not None and np.isfinite(x).all() and np.isfinite(y).all(): X.append(x); Y.append(y); kept.append(r)
        return (np.stack(X),np.stack(Y),kept) if X else (None,None,[])
