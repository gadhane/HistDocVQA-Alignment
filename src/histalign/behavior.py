"""Deterministic answer evaluation; strict text normalization and documented numeric tolerance."""
import re
import unicodedata
from difflib import SequenceMatcher

def norm(x):
    s=unicodedata.normalize('NFKC',str(x)).casefold().strip()
    # Preserve signs, decimals and units; don't remove arbitrary punctuation from numbers.
    return ' '.join(s.split()).rstrip('.')

def number(x):
    s=norm(x).replace(',','')
    try: return float(s.rstrip('%')),s.endswith('%')
    except ValueError: return None

def equal(a,b,numeric=False,tolerance=.05):
    if a is None or b is None: return False
    if norm(a)==norm(b): return True
    x,y=number(a),number(b)
    if numeric and x and y and x[1]==y[1]: return abs(x[0]-y[0])<=tolerance*abs(y[0])+1e-8
    return False

def edit_distance(a,b):
    # Linear-memory Levenshtein, no dependency on a trained scorer.
    a,b=norm(a),norm(b)
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]

def anls(a,b):
    d=edit_distance(a,b)/max(1,len(norm(a)),len(norm(b))); return 1-d if d<.5 else 0.

def evaluate(answer,refs,numeric=False):
    if answer is None or not refs: return None,None
    # Thinking output is retained raw elsewhere. Extract only explicit final-answer marker.
    answer=answer.split('</think>')[-1].strip()
    m=re.search(r'(?:^|\n)(?:final answer|answer)\s*:\s*(.+)$',answer,re.I)
    if m: answer=m.group(1).strip()
    return int(any(equal(answer,r,numeric) for r in refs)),max(anls(answer,r) for r in refs)

def final_answer(answer):
    if answer is None: return None
    a=answer.split('</think>')[-1].strip(); m=re.search(r'(?:^|\n)(?:final answer|answer)\s*:\s*(.+)$',a,re.I)
    return m.group(1).strip() if m else a
