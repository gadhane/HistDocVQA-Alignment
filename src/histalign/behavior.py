"""Deterministic answer evaluation; strict text normalization and documented numeric tolerance."""
import re
import unicodedata

def norm(x):
    s=unicodedata.normalize('NFKC',str(x)).casefold().strip()
    # Preserve signs, decimals and units; don't remove arbitrary punctuation from numbers.
    return ' '.join(s.split()).rstrip('.')

NUM=r'[-+]?(?:\d+(?:,\d{3})+|\d+)?(?:\.\d+)?'
UNIT=re.compile(r'^[$€£¥]?\s*('+NUM+r')\s*%?\*?((?:\s+[^\W\d_][^\s\d]*){0,4})$')

def number(x):
    """(value, is_percent) for a bare number, else None. Strict: no units."""
    s=norm(x).replace(',','')
    try: return float(s.rstrip('%')),s.endswith('%')
    except ValueError: return None

def quantity(x):
    """Value of a number written with optional currency sign, '%' and up to four unit
    words ('68.08 million', '$5', '5.45%', '124.65 billion U.S. dollars', '2015*'): ChartQA gold has no units."""
    m=UNIT.match(norm(x))
    if not m or not re.search(r'\d',m.group(1)): return None
    return float(m.group(1).replace(',',''))

def items(ref,answer):
    """Split a bracketed list reference ('[Gambia, Niger]', as in ChartQA) and an answer
    into items. Answers split on ';', ' and ', '&' or ', ' (comma+space keeps '1,000' whole)."""
    r=[x.strip() for x in norm(ref)[1:-1].split(',') if x.strip()]
    a=[x.strip() for x in re.split(r';|\band\b|&|,\s',norm(answer).strip('[]')) if x.strip()]
    return r,a

def equal(a,b,numeric=False,tolerance=.05):
    if a is None or b is None: return False
    if norm(a)==norm(b): return True
    if norm(b).startswith('[') and norm(b).endswith(']'):
        # List reference: same number of items, matched in any order.
        r,left=items(b,a)
        if len(r)!=len(left) or len(r)<2: return False
        for x in r:
            hit=next((y for y in left if equal(y,x,numeric,tolerance)),None)
            if hit is None: return False
            left.remove(hit)
        return True
    if not numeric: return False
    # Relaxed accuracy (ChartQA): numeric gold within ±5%; '%' and unit words ignored.
    x,y=quantity(a),quantity(b)
    return x is not None and y is not None and abs(x-y)<=tolerance*abs(y)+1e-8

def mentions(answer,ref):
    """Sensitivity rule for sentence answers: the gold value is stated in the answer.
    Numbers must appear with the exact value (no tolerance, avoids chance matches);
    text must appear as whole words; yes/no must open the answer."""
    a,r=norm(answer),norm(ref)
    if r.startswith('[') and r.endswith(']'):
        items_=items(r,'')[0]; return bool(items_) and all(mentions(answer,x) for x in items_)
    if r in ('yes','no'): return re.match(r'\W*'+r+r'\b',a) is not None
    y=quantity(r)
    if y is not None:
        return any(float(v.replace(',',''))==y for v in re.findall(r'\d+(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+',a))
    return re.search(r'(?<!\w)'+re.escape(r)+r'(?!\w)',a) is not None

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

def contains(answer,refs,numeric=False):
    """Lenient sensitivity score: relaxed-correct, or the gold value is stated in a longer answer."""
    if answer is None or not refs: return None
    a=final_answer(answer)
    return int(evaluate(answer,refs,numeric)[0] or any(mentions(a,r) for r in refs))

def final_answer(answer):
    if answer is None: return None
    a=answer.split('</think>')[-1].strip(); m=re.search(r'(?:^|\n)(?:final answer|answer)\s*:\s*(.+)$',a,re.I)
    return m.group(1).strip() if m else a
