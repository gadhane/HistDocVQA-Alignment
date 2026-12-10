"""Independent E0–E7 analyses. Each writes traceable CSVs and figures.
Scientific outcomes never control scheduling. Missing data is reported explicitly.

Alignment rows carry n, sources, a population hash and an mNN source-bootstrap CI.
Where requested they also carry, for that exact population and readout:
  - a shuffled-pairing null: <metric>_null (mean), <metric>_null95, one-sided empirical <metric>_p;
  - grouped-jackknife precision for global metrics: <metric>_se, <metric>_ci_low/high.
Every *_p column gets a Benjamini–Hochberg *_q over its output file (one model x dataset x table).
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest, false_discovery_control
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .metrics import alignment, kernel_alignment, kernels, jackknife, linear_alignment, permuted_alignment, reference_kernel, cosine_kernel, gallery_overlap, auc
from .behavior import evaluate, contains, equal, final_answer, edit_distance, norm, number
from .util import bootstrap, LOG, write_json, digest

NULL_METRICS=('mnn','cknna','cka','rsa')

# E4 baselines. Prospective: available at inference without labels or the finished answer.
# Retrospective: need reference answers or post-answer likelihood; never used for incremental value.
PROSPECTIVE=('confidence','answer_first_prob','cosine','tokens','pixels','question_length')
RETROSPECTIVE=('question_only_correct','reference_correct','answer_logprob')

def layer(readout): return int(readout.split(':')[1])

def final_operation(q):
    ops=q.get('operation')
    if isinstance(ops,list): return str(ops[-1]).split()[0] if ops else 'none'
    return str(ops).split()[0] if ops else 'none'

def answer_type(q):
    a=norm(q['answers'][0]); return 'yes/no' if a in ('yes','no') else 'numeric' if number(a) else 'text'

class Experiments:
    def __init__(self,rows,store,spec,cfg,out):
        self.rows=rows; self.s=store; self.spec=spec; self.cfg=cfg; self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True)
        self.k=cfg.get('k',10); self.seed=cfg.get('seed',42); self.repeats=cfg.get('bootstrap',200)
        self.nperm=cfg.get('null_permutations',cfg.get('permutations',10)); self.blocks=cfg.get('jackknife_blocks',20); self.numeric=cfg.get('numeric_tolerance',False)
        self.views=sorted({v for r in rows for v in r['views']}); self.readouts=store.readouts()
        self.qrows=[{**r,'qid':q['id'],'q':q} for r in rows for q in r['questions'] if q['answers']]
        # All choices made in config before held-out outcomes are inspected.
        splits=cfg.get('analysis_splits',['explore','dev'])
        self.analysis_rows=[r for r in rows if r['split'] in splits]; self.analysis_q=[r for r in self.qrows if r['split'] in splits]
        self.primary=cfg.get('primary_readout','last'); self.fraction=cfg.get('layer_fraction',.5)

    # ---------- readouts and output ----------
    def decoder(self,*pools):
        return [r for r in self.readouts if r.startswith('decoder:') and r.split(':')[2] in pools]
    def chosen(self,pool=None):
        """Decoder readout closest to the configured relative depth."""
        r=self.decoder(pool or self.primary)
        if not r: return None
        maxl=max(map(layer,r)); return min(r,key=lambda x:abs(layer(x)-maxl*self.fraction))
    def write(self,name,data):
        df=pd.DataFrame(data)
        for c in [c for c in df if c.endswith('_p')]:
            pv=pd.to_numeric(df[c],errors='coerce'); ok=pv.notna()
            if ok.any(): df.loc[ok,c[:-2]+'_q']=false_discovery_control(pv[ok].to_numpy())
        df.to_csv(self.out/f'{name}.csv',index=False); return df
    def plot(self,df,x,y,name,group=None,kind='line',band=None):
        """band: optional column drawn dashed per group (e.g. the null 95th percentile)."""
        if df.empty or x not in df or y not in df: return
        fig,ax=plt.subplots(figsize=(9,4.8)); groups=df.groupby(group,dropna=False) if group else [(None,df)]
        for label,g in groups:
            if kind=='bar': ax.bar(g[x].astype(str),g[y],label=label)
            elif kind=='scatter': ax.scatter(g[x],g[y],alpha=.5,label=label)
            else:
                line,=ax.plot(g[x],g[y],marker='o',ms=3,label=label)
                if band in g: ax.plot(g[x],g[band],ls='--',lw=1,color=line.get_color())
        ax.set(xlabel=x,ylabel=y,title=name.replace('_',' ')+(f' (dashed: {band})' if band else '')); ax.tick_params(axis='x',rotation=35)
        if group: ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(self.out/f'{name}.png',dpi=150); plt.close(fig)

    # ---------- alignment with population bookkeeping and nulls ----------
    def summary(self,m,rows,keep_local=False,**kw):
        """mNN CI bootstraps fixed per-sample scores by source (conditional on the neighbourhoods)."""
        if not m:return None
        m=dict(m); local=m.pop('local'); groups=np.array([r['source'] for r in rows]); ok=np.isfinite(local)
        ci=bootstrap(local[ok],groups[ok],repeats=self.repeats,seed=self.seed) if ok.any() else [np.nan,np.nan]
        row={**kw,**m,'mnn_ci_low':ci[0],'mnn_ci_high':ci[1],'sources':len(set(groups)),'population_hash':digest([(r['id'],r.get('qid','')) for r in rows])[:16]}
        if keep_local: row['_local']=pd.DataFrame({'id':[r['id'] for r in rows],'qid':[r.get('qid','') for r in rows],'source':groups,'local':local})
        return row
    @staticmethod
    def permute(rows,rng):
        # Within available dataset strata; unlabelled rows form one stratum.
        keys=np.array([str(r.get('stratum','all')) for r in rows]); idx=np.arange(len(rows))
        for key in np.unique(keys):
            at=np.flatnonzero(keys==key);idx[at]=rng.permutation(at)
        return idx
    def perms(self,rows):
        # Same seed per population: nulls are paired across readouts and reproducible.
        rng=np.random.default_rng(self.seed); return [self.permute(rows,rng) for _ in range(self.nperm)]
    @staticmethod
    def null(m,draws):
        out={}
        for name in NULL_METRICS:
            d=np.array([z.get(name,np.nan) for z in draws],float); d=d[np.isfinite(d)]
            if len(d) and np.isfinite(m.get(name,np.nan)):
                out.update({name+'_null':d.mean(),name+'_null95':np.quantile(d,.95),name+'_p':(1+(d>=m[name]).sum())/(1+len(d))})
        return out
    def uncertainty(self,m,K,L,G,H,rows,k):
        """Shuffled-pairing null and source-block jackknife CIs from kernels built once."""
        draws=[kernel_alignment(K,L[ix],G,None if H is None else H[ix],k) for p in self.perms(rows) for ix in [np.ix_(p,p)]]
        return {**self.null(m,draws),**(jackknife(K,L,G,H,[r['source'] for r in rows],k,self.blocks,self.seed) if self.blocks else {})}
    def calc(self,rows,a,b,ra,rb=None,ca='content',cb='content',k=None,standardized=False,null=False,keep_local=False):
        """null=True adds the shuffled null and jackknife CIs (E1, E2, E6)."""
        x,y,kept=self.s.paired(rows,a,b,ra,rb,ca,cb)
        if len(kept)<4:return None
        k=k or self.k; K,L,G,H=kernels(x,y,standardized); m=kernel_alignment(K,L,G,H,k)
        row=self.summary(m,kept,keep_local,view_a=a,view_b=b,readout=ra,readout_b=rb or ra,condition_a=ca,condition_b=cb,standardized=standardized)
        return row and {**row,**(self.uncertainty(m,K,L,G,H,kept,k) if null else {})}
    def refcalc(self,rows,view,readout,ref,null=False,keep_local=False):
        vals=[]; refs=[]; kept=[]
        for r in rows:
            v=self.s.vector(r['id'],view,readout)
            if v is not None and ref in r['references']: vals.append(v); refs.append(r['references'][ref]); kept.append(r)
        if len(vals)<4:return None
        K,R=cosine_kernel(np.stack(vals)),reference_kernel(refs); m=alignment(K,R,self.k)
        row=self.summary(m,kept,keep_local,view_a=view,view_b='ref:'+ref,readout=readout,readout_b='reference',condition_a='content',condition_b='reference',standardized=False)
        return row and {**row,**(self.uncertainty(m,K,R,None,None,kept,self.k) if null else {})}
    def geometry(self,readouts,rows,null=True,keep_local=False,**tag):
        """View-view (raw and standardized) and view-reference alignment at each readout."""
        out=[]; refs=sorted({k for r in rows for k in r['references']})
        for ro in readouts:
            out+=[self.calc(rows,a,b,ro,standardized=std,null=null,keep_local=keep_local and not std) for a,b in combinations(self.views,2) for std in (False,True)]
            out+=[self.refcalc(rows,a,ro,ref,null,keep_local) for a in self.views for ref in refs]
        return [{**r,**tag} for r in out if r]
    @staticmethod
    def split_local(rows):
        """Move per-sample scores out of summary rows into one long table."""
        local=[r.pop('_local').assign(view_a=r['view_a'],view_b=r['view_b'],readout=r['readout'],population=r.get('population')) for r in rows if '_local' in r]
        return rows,(pd.concat(local,ignore_index=True) if local else pd.DataFrame())

    # ---------- E0 ----------
    def E0(self):
        """Controls on the same matched population; nulls are real permutations."""
        results=[]; rows=self.analysis_rows; rng=np.random.default_rng(self.seed)
        readouts=self.decoder('last','content') if self.cfg.get('e0_all_layers') else sorted({x for p in ('last','content') if (x:=self.chosen(p))})
        for a,b in combinations(self.views,2):
            if 'visual' not in (a,b): continue
            v,t=(a,b) if a=='visual' else (b,a)
            if not any(r['views'].get(t,{}).get('kind')=='text' for r in rows):continue
            for ro in readouts:
                x,y,kept=self.s.paired(rows,v,t,ro)
                for N in sorted({min(n,len(kept)) for n in self.cfg.get('gallery_sizes',[250,500,1000])+[len(kept)]}):
                    if N<4:continue
                    # Subsampled galleries are redrawn so size effects are not one lucky draw.
                    for draw in range(1 if N==len(kept) else self.cfg.get('gallery_draws',3)):
                        idx=rng.permutation(len(kept))[:N]; pop=[kept[i] for i in idx]; X,Y=x[idx],y[idx]
                        for k in self.cfg.get('ks',[5,10,20,50]):
                            if k>=N-1:continue
                            for std in (False,True):
                                tag=dict(pair=f'{v} / {t}',gallery_size=N,gallery_draw=draw,standardized=std)
                                ms=permuted_alignment(X,Y,[np.arange(N)]+[self.permute(pop,rng) for _ in range(self.cfg.get('permutations',5))],k,std)
                                results.append(self.summary(linear_alignment(X,X,k,std),pop,control='self',view_a=v,view_b=v,readout=ro,**tag))
                                results.append(self.summary(ms[0],pop,control='matched',view_a=v,view_b=t,readout=ro,**tag))
                                results+=[self.summary(m,pop,control='permuted',rep=i,view_a=v,view_b=t,readout=ro,**tag) for i,m in enumerate(ms[1:])]
                                for cond in ('benign','noise','blank'):
                                    r=self.calc(pop,v,v if cond=='benign' else t,ro,ca=cond,k=k,standardized=std)
                                    if r:results.append({**r,**tag,'control':cond})
        df=self.write('E0_controls',[r for r in results if r])
        if df.empty:return
        self.write('E0_null_summary',self.e0_null(df))
        z=df[(df.standardized==False)&(df.k==self.k)]; self.plot(z.groupby('control',as_index=False).mnn.mean(),'control','mnn','E0_control_summary',kind='bar')
    @staticmethod
    def e0_null(df):
        """Per setting: controls side by side, empirical chance (mean/SD/95th pct), z, p, self-check."""
        keys=['pair','readout','gallery_size','gallery_draw','k','standardized']; out=[]
        for key,g in df.groupby(keys,dropna=False):
            row=dict(zip(keys,key)); perm=g[g.control=='permuted'].mnn.dropna()
            for c in ('self','matched','benign','noise','blank'):
                s=g[g.control==c].mnn; row[c]=s.iloc[0] if len(s) else np.nan
            sd=perm.std() if len(perm)>1 else np.nan
            row.update(null_mean=perm.mean(),null_sd=sd,null95=perm.quantile(.95) if len(perm) else np.nan,
                       z=(row['matched']-perm.mean())/sd if sd>0 else np.nan,matched_p=(1+(perm>=row['matched']).sum())/(1+len(perm)),
                       self_ok=bool(np.isclose(row['self'],1)))  # implementation sanity: identical views must give mNN = 1
            out.append(row)
        return out

    # ---------- E1 / E2 ----------
    def E1(self):
        ro=self.chosen(); rows=self.analysis_rows
        if not ro:self.write('E1_alignment',[]);return
        # Common population (every view present) makes matrix cells directly comparable.
        common=[r for r in rows if all(self.s.vector(r['id'],v,ro) is not None for v in self.views)]
        res=self.geometry([ro],common,keep_local=True,population='common') if len(common)>=4 else []
        if len(common)<len(rows): res+=self.geometry([ro],rows,population='pairwise')
        # Within-stratum contrasts (e.g. ChartQA column count); nulls permute inside the stratum anyway.
        strata={}
        for r in rows: strata.setdefault(r.get('stratum'),[]).append(r)
        if len(strata)>1:
            for s,rs in sorted(strata.items(),key=lambda x:str(x[0])):
                if len(rs)>=self.cfg.get('min_stratum',30): res+=self.geometry([ro],rs,null=False,population=f'stratum:{s}')
        res,local=self.split_local(res); df=self.write('E1_alignment',res); local.to_csv(self.out/'E1_local.csv',index=False)
        if df.empty:return
        main='common' if (df.population=='common').any() else 'pairwise'
        z=df[(df.standardized==False)&(df.population==main)]; labels=sorted(set(z.view_a)|set(z.view_b)); arr=np.full((len(labels),len(labels)),np.nan)
        for _,r in z.iterrows(): i,j=labels.index(r.view_a),labels.index(r.view_b); arr[i,j]=arr[j,i]=r.mnn
        fig,ax=plt.subplots(figsize=(max(6,len(labels)*.75),max(5,len(labels)*.6))); im=ax.imshow(arr,vmin=0,vmax=1,cmap='viridis'); ax.set_title(f'mNN, {main} population (n in CSV)'); ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right'); ax.set_yticks(range(len(labels)),labels); fig.colorbar(im,ax=ax,label='mNN'); fig.tight_layout(); fig.savefig(self.out/'E1_heatmap.png',dpi=150); plt.close(fig)
        # Factorial subset: same facts as table/narrative x pixels/tokens, on the main population.
        def pick(a,b):
            s=z[((z.view_a==a)&(z.view_b==b))|((z.view_a==b)&(z.view_b==a))]; return s.iloc[0].reindex(['mnn','mnn_null95','n']).to_dict() if len(s) else {}
        self.write('E1_format_modality',[{'contrast':c,'population':main,**pick(a,b)} for c,a,b in [('native_visual_vs_rendered_table','visual','rendered_table'),('table_pixels_vs_tokens','rendered_table','table'),('description_pixels_vs_tokens','rendered_description','description'),('format_at_pixels','rendered_table','rendered_description'),('format_at_tokens','table','description')]])
    def cross_readouts(self):
        """Image views at vision/connector output vs text views along the decoder content path:
        where the token path matches what the visual pathway already encodes. Raw features."""
        enc=[r for r in self.readouts if r.split(':')[0] in ('vision','connector')]
        img={v for r in self.analysis_rows for v,x in r['views'].items() if x['kind']=='image'}
        return [r for ra in enc for a in sorted(img) for b in self.views if b not in img for rb in self.decoder('content')
                if (r:=self.calc(self.analysis_rows,a,b,ra,rb,null=True))]
    def E2(self):
        # Question-pooled readouts need a question; content-only geometry skips them.
        ros=[r for r in self.readouts if not r.endswith(':question')]
        df=self.write('E2_layers',self.geometry(ros,self.analysis_rows)+self.cross_readouts())
        if df.empty:return
        # Same-readout decoder pairs and references (cross-readout rows stay in E2_layers only).
        z=df[(df.standardized==False)&df.readout.str.startswith('decoder:')&((df.readout_b==df.readout)|(df.readout_b=='reference'))].copy(); z['layer']=z.readout.map(layer); z['pool']=z.readout.str.split(':').str[2]
        z['pair']=z.view_a+' / '+z.view_b; z['relative_depth']=z.layer/max(1,z.layer.max())
        # Chance-adjusted against the per-layer shuffled null: deeper layers are more anisotropic.
        if 'mnn_null' in z: z['mnn_above_null']=z.mnn-z.mnn_null
        z.to_csv(self.out/'E2_decoder_profiles.csv',index=False)
        # Limit chart clutter; complete data remain in CSV.
        p=z[(z.pool=='last')&(z.view_a.eq('visual')|z.view_b.eq('visual'))]; self.plot(p.sort_values('layer'),'layer','mnn','E2_layer_profiles','pair',band='mnn_null95')

    # ---------- E3 ----------
    def E3(self):
        """Question conditioning over exactly the same question instances, at every decoder layer.
        last pool:     ΔA = (A_matched,q − A_mismatched,q) − (A_matched,0 − A_mismatched,0)
        question pool: no content-only counterpart, so ΔA = A_matched,q − A_mismatched,q.
        mNN ΔA gets a source-bootstrap CI from per-sample local scores (shared rows by construction).
        """
        results=[]; primary=self.chosen()
        sign={'matched_qa':1,'mismatch_qa':-1,'matched_content':-1,'mismatch_content':1}
        for ro in self.decoder('last','question'):
            qpool=ro.endswith(':question'); conds=[('matched_qa','qa','qa'),('mismatch_qa','qa','mismatch')]+([] if qpool else [('matched_content','content','content'),('mismatch_content','content','mismatch_content')])
            for a,b in combinations(self.views,2):
                for subset in ('all','sufficient','insufficient'):
                    pop=[r for r in self.analysis_q if subset=='all' or (subset=='sufficient' and {a,b}<=set(r['q'].get('sufficient',[]))) or (subset=='insufficient' and bool({a,b}&set(r['q'].get('insufficient',[]))))]
                    pop=[r for r in pop if all(self.s.vector(r['id'],v,ro,c,r['qid'] if c!='content' else '') is not None for _,ca,cb in conds for v,c in ((a,ca),(b,cb)))]
                    for task in ['all']+sorted({r['q'].get('task','unknown') for r in pop}):
                        rs=pop if task=='all' else [r for r in pop if r['q'].get('task','unknown')==task]
                        if len(rs)<4:continue
                        vals={name:self.calc(rs,a,b,ro,ca=ca,cb=cb,keep_local=True) for name,ca,cb in conds}
                        if any(v is None for v in vals.values()):continue
                        locs={n:v.pop('_local') for n,v in vals.items()}; ci=[np.nan,np.nan]
                        if len({len(l) for l in locs.values()})==1:
                            d=sum(sign[n]*l.local.to_numpy() for n,l in locs.items()); ok=np.isfinite(d)
                            ci=bootstrap(d[ok],locs['matched_qa'].source.to_numpy()[ok],repeats=self.repeats,seed=self.seed) if ok.any() else ci
                        base=dict(view_a=a,view_b=b,subset=subset,task=task,n=len(rs),readout=ro,layer=layer(ro),pool=ro.split(':')[2],contrast='question_gap' if qpool else 'did')
                        for metric in ('mnn','cka','debiased_cka','cknna','rsa'):
                            v={n:r[metric] for n,r in vals.items()}
                            results.append({**base,'metric':metric,**v,'delta':sum(sign[n]*x for n,x in v.items()),
                                            'ci_low':ci[0] if metric=='mnn' else np.nan,'ci_high':ci[1] if metric=='mnn' else np.nan})
                        if ro!=primary:continue
                        # Controls at the primary readout, each against matched_qa on its own common rows.
                        for name,cb,vb in [('paraphrase','paraphrase',b),('shuffled_question','shuffled_question',b),('question_only','question_only','question')]:
                            cs=[r for r in rs if self.s.vector(r['id'],vb,ro,cb,r['qid']) is not None]
                            c,m=self.calc(cs,a,vb,ro,ca='qa',cb=cb),self.calc(cs,a,b,ro,ca='qa',cb='qa')
                            if c and m: results.append({**base,'n':c['n'],'metric':name,'control_mnn':c['mnn'],'matched_qa':m['mnn'],'delta':c['mnn']-m['mnn']})
        df=self.write('E3_question',results)
        if df.empty:return
        z=df[(df.metric=='mnn')&(df.task=='all')&(df.subset=='all')].copy(); z['pair']=z.view_a+' / '+z.view_b
        self.plot(z[z.readout==primary],'pair','delta','E3_controlled_question_effect',kind='bar')
        self.plot(z[(z.pool=='last')&(z.view_a.eq('visual')|z.view_b.eq('visual'))].sort_values('layer'),'layer','delta','E3_layer_profiles','pair')

    # ---------- E4 ----------
    def gallery_scores(self,a,b,ro,task,split):
        """Local alignment of `split` questions against a fixed gallery, one question per source
        (so a single document is not over-weighted). Returns (scores, rows, x, y, gallery_n)."""
        cand=[r for r in self.qrows if r['split']=='gallery' and r['q'].get('task','unknown')==task]
        gx,gy,kept=self.s.paired(cand,a,b,ro,ca='qa',cb='qa'); first={}
        for i,r in enumerate(kept): first.setdefault(r['source'],i)
        if len(first)<4:return None
        x,y,rs=self.s.paired([r for r in self.qrows if r['split']==split and r['q'].get('task','unknown')==task],a,b,ro,ca='qa',cb='qa')
        if not rs:return None
        idx=list(first.values()); return gallery_overlap(x,y,gx[idx],gy[idx],self.k),rs,x,y,len(idx)
    def correct(self,r,view,condition='qa'):
        return evaluate(self.s.metadata(r['id'],view,condition,r['qid']).get('answer'),r['q']['answers'],self.numeric)
    def E4_layers(self,tasks):
        """Dev-split AUROC per readout, to choose the E4 layer before test outcomes are inspected."""
        out=[]
        for ro in self.decoder('last','question'):
            for a,b in combinations(self.views,2):
                for task in tasks:
                    g=self.gallery_scores(a,b,ro,task,'dev')
                    if not g:continue
                    y=np.array([np.nan if (c:=self.correct(r,a)[0]) is None else c for r in g[1]],float)
                    out.append(dict(readout=ro,layer=layer(ro),pool=ro.split(':')[2],view_a=a,view_b=b,task=task,n=len(g[1]),auroc=auc(y,g[0])))
        return out
    def incremental(self,df):
        """Incremental value of alignment over prospective baselines: regularized logistic models
        fit on dev documents, scored on test documents, ΔAUROC with a source-bootstrap CI.
        Task enters as fixed effects. Random document effects would be zero for unseen test
        documents, so a mixed model gives the same test predictions as this fixed-effect fit.
        """
        out=[]
        for (a,b),g in df.groupby(['view_a','view_b']):
            for outcome in ('correct_a','consistency'):
                h=g[g.sufficiency!='insufficient'] if outcome=='consistency' else g; dev,test=h[h.split=='dev'],h[h.split=='test']
                if min(len(dev),len(test))<self.cfg.get('min_incremental',20) or dev[outcome].nunique()<2 or test[outcome].nunique()<2:continue
                feats=[c for c in PROSPECTIVE if pd.to_numeric(dev[c],errors='coerce').notna().any()]; tasks=sorted(dev.task.astype(str).unique())
                def design(d,cols):
                    t=pd.DataFrame({f'task={x}':(d.task.astype(str)==x).astype(float) for x in tasks},index=d.index)
                    return pd.concat([t,d[cols].apply(pd.to_numeric,errors='coerce')],axis=1).to_numpy(float)
                pred=[make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(max_iter=1000))
                      .fit(design(dev,cols),dev[outcome]).predict_proba(design(test,cols))[:,1] for cols in (feats,feats+['alignment'])]
                y=test[outcome].to_numpy(float); z=np.column_stack([y,*pred]); delta=lambda d:auc(d[:,0],d[:,2])-auc(d[:,0],d[:,1])
                ci=bootstrap(z,test.source.to_numpy(),delta,self.repeats,self.seed)
                out.append(dict(view_a=a,view_b=b,outcome=outcome,n_dev=len(dev),n_test=len(test),test_sources=test.source.nunique(),features=','.join(feats),
                                auc_baseline=auc(y,pred[0]),auc_with_alignment=auc(y,pred[1]),delta_auc=delta(z),ci_low=ci[0],ci_high=ci[1]))
        return out
    def E4(self):
        """Independent-gallery, pre-answer local alignment vs held-out correctness."""
        ro=self.chosen(); records=[]; perf=[]; tasks=sorted({r['q'].get('task','unknown') for r in self.qrows})
        if not ro:self.write('E4_samples',[]);return
        for r in self.qrows:
            for v in self.views+['question']:
                meta=self.s.metadata(r['id'],v,'question_only' if v=='question' else 'qa',r['qid']); a=meta.get('answer'); correct,score=evaluate(a,r['q']['answers'],self.numeric)
                if correct is not None: perf.append({'id':r['id'],'source':r['source'],'qid':r['qid'],'split':r['split'],'view':v,'task':r['q'].get('task'),'correct':correct,'correct_contains':contains(a,r['q']['answers'],self.numeric),'anls':score,'answer':a,'final_answer':final_answer(a),'truncated':meta.get('answer_may_be_truncated'),'tokens':meta.get('tokens'),'cer':min(edit_distance(final_answer(a),ref)/max(1,len(norm(ref))) for ref in r['q']['answers']) if r['q'].get('task')=='transcription' else None})
        p=self.write('E4_answers',perf)
        if not p.empty:self.write('E4_accuracy',p.groupby(['split','view','task'],dropna=False).agg(n=('correct','size'),accuracy=('correct','mean'),accuracy_contains=('correct_contains','mean'),anls=('anls','mean'),cer=('cer','mean'),truncated=('truncated','mean')).reset_index())
        self.write('E4_dev_layers',self.E4_layers(tasks))
        # Dev samples fit the incremental-value model; every reported association uses test only.
        for a,b,task,split in [(a,b,t,s) for a,b in combinations(self.views,2) for t in tasks for s in ('dev','test')]:
            g=self.gallery_scores(a,b,ro,task,split)
            if not g:continue
            scores,rs,x,y,gallery_n=g
            for i,r in enumerate(rs):
                q=r['q']; ma=self.s.metadata(r['id'],a,'qa',r['qid']);mb=self.s.metadata(r['id'],b,'qa',r['qid'])
                ca,sa=evaluate(ma.get('answer'),q['answers'],self.numeric);cb,sb=evaluate(mb.get('answer'),q['answers'],self.numeric);cq,_=self.correct(r,'question','question_only')
                if ca is None or cb is None:continue
                # Only known task-equivalent pairs support confirmatory consistency.
                sufficient={a,b}<=set(q.get('sufficient',[])); insufficient=bool({a,b}&set(q.get('insufficient',[])))
                cosine=float(np.dot(x[i],y[i])/(np.linalg.norm(x[i])*np.linalg.norm(y[i])+1e-12)) if x.shape[1]==y.shape[1] else np.nan
                records.append({'id':r['id'],'qid':r['qid'],'source':r['source'],'split':split,'task':task,'view_a':a,'view_b':b,'alignment':scores[i],'gallery_n':gallery_n,'correct_a':ca,'correct_b':cb,'correct_a_contains':contains(ma.get('answer'),q['answers'],self.numeric),'correct_b_contains':contains(mb.get('answer'),q['answers'],self.numeric),'anls_a':sa,'anls_b':sb,'consistency':int(equal(final_answer(ma['answer']),final_answer(mb['answer']),self.numeric)),'sufficiency':'sufficient' if sufficient else 'insufficient' if insufficient else 'unknown','question_only_correct':cq,'confidence':ma.get('confidence'),'answer_first_prob':ma.get('answer_first_prob'),'answer_logprob':ma.get('answer_logprob'),'tokens':ma.get('tokens'),'pixels':sum(w*h for w,h in ma.get('image_size') or []) or None,'truncated_a':ma.get('answer_may_be_truncated'),'truncated_b':mb.get('answer_may_be_truncated'),'cosine':cosine,'reference_correct':cb,'ocr_quality':q.get('ocr_quality'),'question_length':len(q['text'].split()),'document_length':len(r['views'][a]['value']) if r['views'][a]['kind']=='text' else None})
        df=self.write('E4_samples',records); summary=[]; bins=[]; consistency=[]
        if not df.empty:
            self.write('E4_incremental',self.incremental(df))
            for (a,b,t,suff),g in df[df.split=='test'].groupby(['view_a','view_b','task','sufficiency']):
                # Consistency and correctness are distinct: consistent-but-wrong is its own outcome.
                cons=g.consistency==1; wrong=(g.correct_a==0)&(g.correct_b==0)
                consistency.append(dict(view_a=a,view_b=b,task=t,sufficiency=suff,n=len(g),sources=g.source.nunique(),consistent=cons.mean(),both_correct=((g.correct_a==1)&(g.correct_b==1)).mean(),consistent_wrong=(cons&wrong).mean(),inconsistent=(~cons).mean()))
                # *_contains: sensitivity outcome (gold stated inside a sentence answer).
                for outcome in ('correct_a','correct_b','consistency','correct_a_contains','correct_b_contains'):
                    if outcome=='consistency' and suff=='insufficient':continue
                    g2=g[np.isfinite(g.alignment)].copy(); yy=g2[outcome].to_numpy(); score=g2.alignment.to_numpy(); vals=np.column_stack([yy,score]); ci=bootstrap(vals,g2.source,lambda z:auc(z[:,0],z[:,1]),self.repeats,self.seed) if len(g2) else [np.nan,np.nan]
                    a_=auc(yy,score)
                    # Effect size: Cliff's delta = 2·AUROC − 1, plus group means of alignment.
                    row=dict(view_a=a,view_b=b,task=t,sufficiency=suff,outcome=outcome,n=len(g2),sources=g2.source.nunique(),auroc=a_,ci_low=ci[0],ci_high=ci[1],cliffs_delta=2*a_-1,mean_alignment_pos=score[yy==1].mean() if (yy==1).any() else np.nan,mean_alignment_neg=score[yy==0].mean() if (yy==0).any() else np.nan)
                    for base in PROSPECTIVE+RETROSPECTIVE:
                        if base=='reference_correct' and not outcome.startswith('correct_a'):continue # no target leakage baseline
                        base_score=pd.to_numeric(g2[base],errors='coerce').to_numpy(float)
                        row[('auc_pro_' if base in PROSPECTIVE else 'auc_retro_')+base]=auc(yy,base_score)
                        valid=np.isfinite(base_score)&np.isfinite(score)
                        if base in ('cosine','confidence') and valid.sum()>3:
                            comparison=np.column_stack([yy[valid],score[valid],base_score[valid]])
                            delta=lambda z:auc(z[:,0],z[:,1])-auc(z[:,0],z[:,2])
                            bounds=bootstrap(comparison,g2.source.to_numpy()[valid],delta,self.repeats,self.seed)
                            row['delta_auc_'+base]=delta(comparison);row['delta_ci_low_'+base]=bounds[0];row['delta_ci_high_'+base]=bounds[1]
                    summary.append(row)
                    if len(g2)>4:
                        g2['bin']=pd.qcut(g2.alignment,5,duplicates='drop')
                        for i,(_,h) in enumerate(g2.groupby('bin',observed=True)):bins.append({'pair':a+' / '+b,'task':t,'sufficiency':suff,'outcome':outcome,'bin':i,'n':len(h),'mean_alignment':h.alignment.mean(),'rate':h[outcome].mean()})
        self.write('E4_auroc',summary); self.write('E4_consistency',consistency); z=self.write('E4_quantiles',bins)
        if not z.empty:self.plot(z[z.outcome=='correct_a'].groupby('bin',as_index=False).rate.mean(),'bin','rate','E4_accuracy_by_alignment_quantile')

    # ---------- E6 ----------
    def E6(self):
        """Input+question vs separately encoded reasoning references, with nulls, jackknife CIs and
        correctness AUROC. Stratified by task, final program operation and answer type, so operation
        recognition is not confounded with answer semantics; strata below min_stratum are skipped."""
        ro=self.chosen(); out=[]; sample=[]; qindex={(r['id'],r['qid']):r for r in self.analysis_q}
        strata={'all':lambda q:'all','task':lambda q:q.get('task','unknown'),'final_operation':final_operation,'answer_type':answer_type}
        for by,key in strata.items() if ro else []:
            groups=defaultdict(list)
            for r in self.analysis_q: groups[key(r['q'])].append(r)
            for value,pop in sorted(groups.items()):
                if by!='all' and len(pop)<self.cfg.get('min_stratum',30):continue
                for v in self.views:
                    for ref in ('operation','program','evidence','rationale','qa_reference'):
                        row=self.calc(pop,v,ref,ro,ca='qa',cb='reason',null=True,keep_local=True)
                        if not row:continue
                        loc=row.pop('_local'); recs=[]
                        for s in loc.itertuples():
                            r=qindex[(s.id,s.qid)]; pred=self.s.metadata(r['id'],v,'qa',r['qid']).get('answer'); correct,_=evaluate(pred,r['q']['answers'],self.numeric)
                            recs.append({'id':s.id,'qid':s.qid,'source':s.source,'view':v,'reference':ref,'task':r['q'].get('task','unknown'),'final_operation':final_operation(r['q']),'answer_type':answer_type(r['q']),'alignment':s.local,'correct':correct,'generated_output':pred})
                        if by=='all': sample+=recs  # per-sample rows once; strata are recoverable from columns
                        g=pd.DataFrame(recs); z=np.column_stack([pd.to_numeric(g.correct,errors='coerce').to_numpy(float),g.alignment.to_numpy(float)])
                        ci=bootstrap(z,g.source.to_numpy(),lambda d:auc(d[:,0],d[:,1]),self.repeats,self.seed)
                        out.append({**row,'stratum_by':by,'stratum':value,'view':v,'reference':ref,'auroc_correct':auc(z[:,0],z[:,1]),'auroc_ci_low':ci[0],'auroc_ci_high':ci[1]})
        df=self.write('E6_alignment',out); p=self.write('E6_samples',sample)
        if not df.empty:self.plot(df[df.stratum_by=='all'].groupby('reference',as_index=False).mnn.mean(),'reference','mnn','E6_reasoning_alignment',kind='bar')
        if not p.empty:self.write('E6_correct_vs_wrong',p.groupby(['view','reference','task','final_operation','answer_type','correct'],dropna=False).alignment.agg(['mean','count']).reset_index())

    # ---------- E7 ----------
    def E7(self):
        """Distance from the original to information-preserving (x+), task-changing (x−) and,
        when available, irrelevant semantic (x0: data change, same answer) edits, per readout.
        ranking: d(x−) > d(x+). ranking_irrelevant: d(x−) > d(x0), i.e. task relevance beyond
        any semantic change of similar size. Ties count 0.5."""
        out=[]; edits=('positive','negative','irrelevant')
        def dist(a,b):return float(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
        def same(a,b):return equal(final_answer(a),final_answer(b),self.numeric)
        def rank(far,near):return float(far>near)+.5*float(far==near)
        # E7 selects nothing on these rows (fixed edits, no tuning), so it may use every split.
        splits=self.cfg.get('e7_splits'); rows=[r for r in self.rows if r['split'] in splits] if splits else self.analysis_rows
        for r in rows:
            p=r.get('perturbation')
            if not p:continue
            names=['original']+[n for n in edits if n in p['views']]
            answers={n:self.s.metadata(r['id'],n,'edit','edit').get('answer') for n in names}
            item={'id':r['id'],'source':r['source'],'task':p.get('task'),'origin':p.get('origin','provided'),'correct_original':evaluate(answers['original'],p['answers']['original'],True)[0],'answer_original':answers['original']}
            for n in names[1:]:
                # Behavioural sensitivity: x− should change the answer, x+ and x0 should not.
                item.update({f'pixel_rmse_{n}':p.get('pixel_rmse',{}).get(n),f'correct_{n}':evaluate(answers[n],p['answers'][n],True)[0],f'answer_{n}':answers[n],
                             f'flip_{n}':None if answers[n] is None or answers['original'] is None else int(not same(answers['original'],answers[n]))})
            for ro in self.decoder('last','content'):
                vs={n:self.s.vector(r['id'],n,ro,'edit','edit') for n in names}
                if any(vs[n] is None for n in ('original','positive','negative')):continue
                d={n:dist(vs['original'],v) for n,v in vs.items() if n!='original' and v is not None}
                row={**item,'readout':ro,'layer':layer(ro),'pool':ro.split(':')[2],**{f'{n}_distance':x for n,x in d.items()},'margin':d['negative']-d['positive'],'ranking':rank(d['negative'],d['positive'])}
                if 'irrelevant' in d: row.update(margin_irrelevant=d['negative']-d['irrelevant'],ranking_irrelevant=rank(d['negative'],d['irrelevant']))
                out.append(row)
        df=self.write('E7_perturbations',out)
        if df.empty:return
        def stats(g):
            # S with a source-bootstrap CI and a one-sided sign test against chance (ties excluded).
            res={'n':len(g),'sources':g.source.nunique()}
            for col in [c for c in ('ranking','ranking_irrelevant') if c in g and g[c].notna().any()]:
                v=g[col].dropna(); wins,n=int((v==1).sum()),int((v!=.5).sum()); ci=bootstrap(v.to_numpy(),g.loc[v.index,'source'].to_numpy(),repeats=self.repeats,seed=self.seed)
                res.update({col:v.mean(),col+'_ci_low':ci[0],col+'_ci_high':ci[1],col+'_sign_p':binomtest(wins,n,.5,alternative='greater').pvalue if n else np.nan})
            for col in [c for c in g if c.startswith(('margin','flip_')) or c.endswith('_distance')]: res[col]=pd.to_numeric(g[col],errors='coerce').mean()
            return pd.Series(res)
        keys=['readout','layer','pool','origin']
        z=self.write('E7_summary',df.groupby(keys).apply(stats,include_groups=False).reset_index())
        a=pd.to_numeric(df.pixel_rmse_positive,errors='coerce');b=pd.to_numeric(df.pixel_rmse_negative,errors='coerce'); matched=df[(a>0)&(b>0)&(a/b>=.5)&(a/b<=2.)]
        self.write('E7_magnitude_matched',matched.groupby(keys).apply(stats,include_groups=False).reset_index() if len(matched) else [])
        self.plot(z[z.pool=='last'].sort_values('layer'),'layer','ranking','E7_semantic_sensitivity','origin')

    def run(self,exps):
        status={}
        for e in exps:
            if e=='E5':continue # cross-model aggregation handled separately
            LOG.info('Running %s -> %s',e,self.out)
            try:
                getattr(self,e)(); files=list(self.out.glob(e+'_*.csv')); counts={f.name:max(0,len(pd.read_csv(f))) if f.stat().st_size>1 else 0 for f in files}; status[e]={'rows':counts,'status':'complete' if any(counts.values()) else 'not_available'}
            except Exception as err:
                LOG.exception('%s failed',e);status[e]={'status':'error','reason':str(err)}
        write_json(self.out/'experiment_status.json',status)
        return status
