"""E5 and independent encoder comparisons, on common source instances."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .metrics import linear_alignment
from .util import bootstrap, write_json
from .experiments import Experiments
from .behavior import evaluate


def compare_checkpoints(rows, stores, specs, cfg, out):
    """Paired same-example layer comparisons; checkpoints are not independent samples."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True); results=[]
    names=[s['name'] for s in specs if s['name'] in stores and s['backend'] in ('vlm','mock')]
    splits=cfg.get('analysis_splits',['explore','dev']); pop=[r for r in rows if r['split'] in splits]; views=sorted({v for r in pop for v in r['views']})
    readers={n:Experiments(rows,stores[n],next(s for s in specs if s['name']==n),cfg,out) for n in names}
    for n1,n2 in combinations(names,2):
        r1,r2=readers[n1],readers[n2]
        # Matched relative-depth positions, not absolute layer numbers across architectures.
        for frac in [0,.25,.5,.75,1.]:
            r1.fraction=r2.fraction=frac; ro1,ro2=r1.chosen(),r2.chosen()
            if not ro1 or not ro2:continue
            for a,b in combinations(views,2):
                vectors=[]; kept=[]
                for r in pop:
                    v=[stores[n].vector(r['id'],view,ro) for n,ro in [(n1,ro1),(n2,ro2)] for view in (a,b)]
                    if all(z is not None for z in v): vectors.append(v);kept.append(r)
                if len(kept)<4:continue
                x,y,u,v=[np.stack([r[i] for r in vectors]) for i in range(4)]
                m1,m2=linear_alignment(x,y,cfg.get('k',10)),linear_alignment(u,v,cfg.get('k',10))
                if not m1 or not m2:continue # degenerate geometry returns {}
                delta=m2['local']-m1['local']; ok=np.isfinite(delta); groups=np.array([r['source'] for r in kept]); ci=bootstrap(delta[ok],groups[ok],repeats=cfg.get('bootstrap',200)) if ok.any() else [np.nan,np.nan]
                metrics={f'{m}_{s}':r[m] for m in ('mnn','adjusted_mnn','cknna','cka','debiased_cka','rsa') for s,r in (('a',m1),('b',m2))}
                results.append(dict(model_a=n1,model_b=n2,view_a=a,view_b=b,relative_depth=frac,readout_a=ro1,readout_b=ro2,n=len(kept),sources=len(set(groups)),**metrics,delta_mnn=m2['mnn']-m1['mnn'],ci_low=ci[0],ci_high=ci[1]))
    df=pd.DataFrame(results);df.to_csv(out/'E5_paired_checkpoints.csv',index=False)
    if not df.empty:
        fig,ax=plt.subplots(figsize=(9,5)); p=df[(df.view_a=='visual')|(df.view_b=='visual')]
        for (a,b),g in p.groupby(['model_a','model_b']):
            g=g.groupby('relative_depth',as_index=False).delta_mnn.mean();ax.plot(g.relative_depth,g.delta_mnn,marker='o',label=b+' − '+a)
        ax.axhline(0,color='gray',lw=1);ax.set(xlabel='Relative decoder depth',ylabel='Mean paired Δ mNN (visual pairs)',title='E5 · Checkpoint comparison');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'E5_checkpoint_differences.png',dpi=150);plt.close(fig)
    # Separate actual behavior (including transcription tasks if supplied by manifest).
    behavior=[]
    for n in names:
        for r in rows:
            if r['split']!='test':continue
            for q in r['questions']:
                for view in r['views']:
                    meta=stores[n].metadata(r['id'],view,'qa',q['id']); correct,score=evaluate(meta.get('answer'),q['answers'],cfg.get('numeric_tolerance',False))
                    if correct is not None:behavior.append(dict(model=n,id=r['id'],source=r['source'],view=view,task=q.get('task'),correct=correct,anls=score))
    b=pd.DataFrame(behavior); b.to_csv(out/'E5_behavior.csv',index=False)
    # Per-model accuracy; task keeps transcription and VQA separate, as the plan requires.
    if not b.empty: b.groupby(['model','task','view'],dropna=False).agg(n=('correct','size'),sources=('source','nunique'),accuracy=('correct','mean'),anls=('anls','mean')).reset_index().to_csv(out/'E5_accuracy.csv',index=False)
    write_json(out/'E5_status.json',{'status':'complete' if results else 'not_available','paired_rows':len(results),'model_count':len(names),'note':'Descriptive paired checkpoint comparisons; no causal or independent-family claim.'})


def independent_encoders(rows,stores,specs,cfg,out):
    """Setting A: visual encoder vs text encoder using sample geometry only."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True); records=[]
    vision=[s['name'] for s in specs if s['backend']=='vision_encoder' and s['name'] in stores]; text=[s['name'] for s in specs if s['backend']=='text_encoder' and s['name'] in stores]
    for a in vision:
        for b in text:
            for v in sorted({k for r in rows for k,x in r['views'].items() if x['kind']=='image'}):
                for t in sorted({k for r in rows for k,x in r['views'].items() if x['kind']=='text'}):
                    xs=[];ys=[]
                    for r in rows:
                        if r['split'] not in cfg.get('analysis_splits',['explore','dev']):continue
                        x=stores[a].vector(r['id'],v,'encoder:0:content');y=stores[b].vector(r['id'],t,'encoder:0:content')
                        if x is not None and y is not None:xs.append(x);ys.append(y)
                    if len(xs)<4:continue
                    m=linear_alignment(np.stack(xs),np.stack(ys),cfg.get('k',10))
                    if not m:continue # degenerate geometry returns {}
                    m.pop('local');records.append(dict(vision_model=a,text_model=b,visual_view=v,text_view=t,**m))
    pd.DataFrame(records).to_csv(out/'E1_independent_encoders.csv',index=False)
