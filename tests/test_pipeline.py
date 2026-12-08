"""Fast deterministic checks; real checkpoint integration is a separate GPU smoke test."""
import json
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from histalign.metrics import linear_alignment, permuted_alignment, kernels, jackknife, masked_hsic, gallery_overlap, reference_kernel
from histalign.behavior import evaluate, anls, equal
from histalign.data import prepare, image, text, instance, question
from histalign.util import write_jsonl
from histalign.cache import Cache,plan,extract
from histalign.store import Store


def test_geometry():
    rng=np.random.default_rng(42); x=rng.normal(size=(30,7)); y=x@np.linalg.qr(rng.normal(size=(7,7)))[0]
    m=linear_alignment(x,y,5)
    assert m['mnn']==1 and m['cka']==pytest.approx(1) and m['debiased_cka']==pytest.approx(1)
    if np.isfinite(m['cknna']):assert m['cknna']==pytest.approx(1)
    shuffled=linear_alignment(x,y[rng.permutation(len(y))],5)
    assert shuffled['mnn']<.5
    assert np.isnan(linear_alignment(x,np.ones((30,3)),5)['mnn'])


def test_permuted_alignment_matches_recompute():
    # Permuting precomputed kernels must equal recomputing on shuffled features.
    rng=np.random.default_rng(3); x=rng.normal(size=(25,6)); y=x+rng.normal(size=(25,6)); p=rng.permutation(25)
    for std in (False,True):
        fast=permuted_alignment(x,y,[p],5,std)[0]; slow=linear_alignment(x,y[p],5,std)
        for m in ('mnn','cknna','cka','debiased_cka','rsa'): assert fast[m]==pytest.approx(slow[m])


def test_jackknife():
    rng=np.random.default_rng(5); x=rng.normal(size=(40,6)); y=x+.5*rng.normal(size=(40,6)); groups=np.repeat(np.arange(20),2)
    j=jackknife(*kernels(x,y),groups,5,blocks=10); m=linear_alignment(x,y,5)
    for name in ('cka','rsa','debiased_cka'): assert j[name+'_se']>0 and j[name+'_ci_low']<m[name]<j[name+'_ci_high']
    assert jackknife(*kernels(x,y),np.zeros(40),5)=={}  # one source: no precision estimate


def test_bh_q_values(tmp_path):
    from histalign.experiments import Experiments
    df=Experiments.write(type('E',(),{'out':tmp_path})(),'t',{'mnn_p':[.01,.04,.5,None]})
    assert list(df.mnn_q.round(3)[:3])==[.03,.06,.5] and np.isnan(df.mnn_q[3])


def test_hsic_formula():
    # Directed masks: verify optimized expression equals the direct matrix expression.
    rng=np.random.default_rng(1); a=rng.random((8,8)); b=rng.random((8,8));np.fill_diagonal(a,0);np.fill_diagonal(b,0);n=8
    expected=(np.trace(a@b)+a.sum()*b.sum()/((n-1)*(n-2))-2*(a@b).sum()/(n-2))/(n*(n-3))
    assert masked_hsic(a,b)==pytest.approx(expected)


def test_gallery():
    rng=np.random.default_rng(4);x=rng.normal(size=(7,4));g=rng.normal(size=(15,4))
    np.testing.assert_array_equal(gallery_overlap(x,x,g,g,3),np.ones(7))


def test_references():
    a={'kind':'graph','value':{'nodes':{'1':'car','2':'person'},'edges':[['1','2','near']]}}
    b={'kind':'graph','value':{'nodes':{'b':'person','a':'car'},'edges':[['a','b','near']]}}
    assert reference_kernel([a,b])[0,1]==pytest.approx(1)


def test_answer():
    assert evaluate('40',['41'],True)[0]==1
    assert evaluate('40',['41'],False)[0]==0
    assert anls('cat','cat')==1
    assert equal('20%','20',True)  # relaxed accuracy ignores '%' (ChartQA gold has no units)
    assert not equal('-3','3',True)


def test_data_manifest_and_cache(tmp_path):
    p=tmp_path/'page.png';Image.new('RGB',(16,16),'white').save(p)
    rows=[instance(str(i),'same-page' if i<2 else str(i),{'visual':image(p),'text':text(str(i))},[question('q','What is the number?',str(i),'number')],{'words':{'kind':'text','value':str(i)}}) for i in range(8)]
    manifest=tmp_path/'rows.jsonl';write_jsonl(manifest,rows)
    prepared=prepare({'name':'test','adapter':'manifest','path':str(manifest)},tmp_path/'data',42)
    assert prepared[0]['split']==prepared[1]['split']
    req=plan(prepared,['E1','E3','E4'],tmp_path/'data',42);cache=Cache(tmp_path/'cache');spec={'name':'test','backend':'mock'};index=tmp_path/'index.jsonl'
    extract(spec,req,cache,index);s=Store(cache,index)
    assert s.vector('0','visual','decoder:0:last') is not None
    assert s.metadata('0','visual','qa','q')['answer'] is not None
    assert cache.key(spec,prepared[0]['views']['visual'],None)==cache.key(spec,prepared[1]['views']['visual'],None)
    n=len(list((tmp_path/'cache').rglob('*.npz')));extract(spec,req,cache,index,cache_only=True);assert n==len(list((tmp_path/'cache').rglob('*.npz')))
    # Running on another GPU must reuse the same cache entries.
    assert cache.key({**spec,'device':'cuda:1'},prepared[0]['views']['visual'],None)==cache.key(spec,prepared[0]['views']['visual'],None)
    summary=pd.read_csv(index.with_suffix('.summary.csv'))
    assert summary.ok.sum()==len(req) and summary[['failed','missing','empty_content','empty_question']].sum().sum()==0
    # The mismatch preserves the target question, but sources are disjoint.
    for r in req:
        if r['condition']=='mismatch':
            assert r['question']=='What is the number?'
            assert prepared[int(r['mismatch_id'])]['source']!=r['source']


def test_chartqa_adapter(tmp_path):
    base=tmp_path/'test';(base/'png').mkdir(parents=True);(base/'tables').mkdir()
    Image.new('RGB',(40,40),'white').save(base/'png'/'a.png');(base/'tables'/'a.csv').write_text('item,value\nA,10\nB,30\nC,20\n')
    (base/'test_human.json').write_text(json.dumps([{'imgname':'a.png','query':'Largest?','label':'B'}]))
    rows=prepare({'name':'chart','adapter':'chartqa','root':str(tmp_path),'split':'test'},tmp_path/'data',42)
    assert rows[0]['perturbation']['answers']['negative']==['A']
    # Irrelevant edit swaps min (A) and the largest non-max (C): data changes, answer stays B.
    p=rows[0]['perturbation']; assert p['answers']['irrelevant']==['B'] and p['pixel_rmse']['irrelevant']>0
    assert rows[0]['views']['table']['value'].startswith('item,value')

def test_balanced_sampling():
    from histalign.data import balanced, chart_family
    names=[f'{i:05d}.png' for i in range(10)]+[f'two_col_{i}.png' for i in range(10)]+['OECD_A_FRA.png']
    s=balanced(names,chart_family,1)
    assert sorted(s)==sorted(names) and s==balanced(names,chart_family,1)
    assert {chart_family(n) for n in s[:3]}=={'pew','two_col','oecd'}

def test_list_answers():
    from histalign.behavior import evaluate
    assert evaluate('2023 and 2017',['[2017, 2023]'])[0]==1
    assert evaluate('2017',['[2017, 2023]'])[0]==0
    assert evaluate('1,000',['1000'],numeric=True)[0]==1

def test_relaxed_and_contains_scoring():
    from histalign.behavior import evaluate, contains
    relaxed=lambda a,r:evaluate(a,[r],True)[0]
    # Relaxed accuracy: ±5% on numbers, '%', currency and unit words ignored.
    assert relaxed('5.45%','5.45') and relaxed('68.08 million','68.08') and relaxed('$1,200','1200') and relaxed('104','100') and relaxed('124.65 billion U.S. dollars','124.65') and relaxed('2015*','2015')
    assert not relaxed('106','100') and not relaxed('The value is 13942.','13942') and not relaxed('Islands','Solomon Islands')
    assert evaluate('5.45%',['5.45'],False)[0]==0  # strict mode unchanged
    # Contains: gold stated in a sentence; exact numeric value, whole words, yes/no first.
    assert contains('The value shown for cocaine is 13942.',['13942'],True)==1
    assert contains('Solomon Islands received the highest aid',['Solomon Islands'],True)==1
    assert contains('Yes, it is',['Yes'],True)==1 and contains('It is not yes',['Yes'],True)==0
    assert contains('In 2017 it was 45',['46'],True)==0 and contains('Islands',['Solomon Islands'],True)==0
    assert contains('Niger, then Gambia',['[Gambia, Niger]'],True)==1 and contains(None,['1'])is None
