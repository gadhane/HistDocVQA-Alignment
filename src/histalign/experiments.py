"""Independent E0–E7 analyses. Each writes traceable CSVs and figures.
Scientific outcomes never control scheduling. Missing data is reported explicitly.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from .metrics import alignment, linear_alignment, reference_kernel, cosine_kernel, gallery_overlap, auc
from .behavior import evaluate, equal, final_answer, edit_distance, norm
from .util import bootstrap, LOG, write_json, digest

class Experiments:
    def __init__(self,rows,store,spec,cfg,out):
        self.rows=rows; self.s=store; self.spec=spec; self.cfg=cfg; self.out=Path(out); self.out.mkdir(parents=True,exist_ok=True)
        self.k=cfg.get('k',10); self.seed=cfg.get('seed',42); self.repeats=cfg.get('bootstrap',200)
        self.views=sorted({v for r in rows for v in r['views']}); self.readouts=store.readouts(); self.qrows=[{**r,'qid':q['id'],'q':q} for r in rows for q in r['questions'] if q['answers']]
        # All choices made in config before held-out outcomes are inspected.
        self.analysis_rows=[r for r in rows if r['split'] in cfg.get('analysis_splits',['explore','dev'])]
        self.analysis_q=[r for r in self.qrows if r['split'] in cfg.get('analysis_splits',['explore','dev'])]
        self.primary=cfg.get('primary_readout','last'); self.fraction=cfg.get('layer_fraction',.5)
    def chosen(self,pool=None):
        pool=pool or self.primary; r=[x for x in self.readouts if x.startswith('decoder:') and x.endswith(':'+pool)]
        if not r: return None
        maxl=max(int(x.split(':')[1]) for x in r); return min(r,key=lambda x:abs(int(x.split(':')[1])-maxl*self.fraction))
    def write(self,name,data):
        df=pd.DataFrame(data); df.to_csv(self.out/f'{name}.csv',index=False); return df
    def plot(self,df,x,y,name,group=None,kind='line'):
        if df.empty or x not in df or y not in df: return
        fig,ax=plt.subplots(figsize=(9,4.8)); groups=df.groupby(group,dropna=False) if group else [(None,df)]
        for label,g in groups:
            if kind=='bar': ax.bar(g[x].astype(str),g[y],label=label)
            elif kind=='scatter': ax.scatter(g[x],g[y],alpha=.5,label=label)
            else: ax.plot(g[x],g[y],marker='o',ms=3,label=label)
        ax.set(xlabel=x,ylabel=y,title=name.replace('_',' ')); ax.tick_params(axis='x',rotation=35)
        if group: ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(self.out/f'{name}.png',dpi=150); plt.close(fig)
    def summary(self,m,rows,**kw):
        if not m:return None
        local=m.pop('local'); valid=np.isfinite(local); groups=np.array([r['source'] for r in rows]); ci=bootstrap(local[valid],groups[valid],repeats=self.repeats,seed=self.seed) if valid.any() else [np.nan,np.nan]
        return {**kw,**m,'mnn_ci_low':ci[0],'mnn_ci_high':ci[1],'sources':len(set(groups)),'population_hash':digest([(r['id'],r.get('qid','')) for r in rows])[:16]}
    def calc(self,rows,a,b,ra,rb=None,ca='content',cb='content',k=None,standardized=False):
        x,y,kept=self.s.paired(rows,a,b,ra,rb,ca,cb)
        if len(kept)<4:return None
        return self.summary(linear_alignment(x,y,k or self.k,standardized),kept,view_a=a,view_b=b,readout=ra,readout_b=rb or ra,condition_a=ca,condition_b=cb,standardized=standardized)
    def refcalc(self,rows,view,readout,ref):
        vals=[]; refs=[]; kept=[]
        for r in rows:
            v=self.s.vector(r['id'],view,readout)
            if v is not None and ref in r['references']: vals.append(v); refs.append(r['references'][ref]); kept.append(r)
        if len(vals)<4:return None
        return self.summary(alignment(cosine_kernel(np.stack(vals)),reference_kernel(refs),self.k),kept,view_a=view,view_b='ref:'+ref,readout=readout,readout_b='reference',condition_a='content',condition_b='reference',standardized=False)
    @staticmethod
    def permute(rows,rng):
        # Within available dataset strata; unlabelled rows form one stratum.
        keys=np.array([str(r.get('stratum','all')) for r in rows]); idx=np.arange(len(rows))
        for key in np.unique(keys):
            at=np.flatnonzero(keys==key);idx[at]=rng.permutation(at)
        return idx
    def E0(self):
        """Controls on the same matched population; nulls are real permutations."""
        results=[]; rows=self.analysis_rows; readouts=[r for r in self.readouts if r.endswith((':last',':content')) and r.startswith('decoder:')]
        # Use a few readouts for E0, not every layer unless requested.
        if not self.cfg.get('e0_all_layers'): readouts=sorted({x for p in ['last','content'] if (x:=self.chosen(p))})
        rng=np.random.default_rng(self.seed)
        for a,b in combinations(self.views,2):
            if a!='visual' and b!='visual': continue
            v,t=(a,b) if a=='visual' else (b,a)
            if not any(r['views'].get(t,{}).get('kind')=='text' for r in rows):continue
            for ro in readouts:
                x,y,kept=self.s.paired(rows,v,t,ro)
                if len(kept)<4:continue
                for N in sorted(set(min(n,len(kept)) for n in self.cfg.get('gallery_sizes',[250,500,1000])+[len(kept)])):
                    if N<4:continue
                    idx=rng.permutation(len(kept))[:N]; pop=[kept[i] for i in idx]; X=x[idx]; Y=y[idx]
                    for k in self.cfg.get('ks',[5,10,20,50]):
                        if k>=N-1:continue
                        for standardized in (False,True):
                            # Permute repeatedly to estimate empirical chance, not a single lucky null.
                            for name,A,B in [('self',X,X),('matched',X,Y)]:
                                r=self.summary(linear_alignment(A,B,k,standardized),pop,control=name,view_a=v,view_b=t,readout=ro,standardized=standardized); results.append(r)
                            for rep in range(self.cfg.get('permutations',5)):
                                r=self.summary(linear_alignment(X,Y[self.permute(pop,rng)],k,standardized),pop,control='permuted',rep=rep,view_a=v,view_b=t,readout=ro,standardized=standardized); results.append(r)
                            for cond in ('benign','noise','blank'):
                                r=self.calc(pop,v,v if cond=='benign' else t,ro,ca=cond,k=k,standardized=standardized)
                                if r:results.append({**r,'control':cond})
        df=self.write('E0_controls',results)
        if not df.empty:
            z=df[(df.standardized==False)&(df.k==self.k)]; self.plot(z.groupby('control',as_index=False).mnn.mean(),'control','mnn','E0_control_summary',kind='bar')
    def geometry(self,readouts):
        out=[]; refs=sorted({k for r in self.analysis_rows for k in r['references']})
        for ro in readouts:
            for a,b in combinations(self.views,2):
                for std in (False,True):
                    r=self.calc(self.analysis_rows,a,b,ro,standardized=std)
                    if r:out.append(r)
            for a in self.views:
                for ref in refs:
                    r=self.refcalc(self.analysis_rows,a,ro,ref)
                    if r:out.append(r)
        return out
    def E1(self):
        ro=self.chosen(); df=self.write('E1_alignment',self.geometry([ro]) if ro else [])
        if df.empty:return
        z=df[df.standardized==False]; labels=sorted(set(z.view_a)|set(z.view_b)); arr=np.full((len(labels),len(labels)),np.nan)
        for _,r in z.iterrows(): i,j=labels.index(r.view_a),labels.index(r.view_b); arr[i,j]=arr[j,i]=r.mnn
        fig,ax=plt.subplots(figsize=(max(6,len(labels)*.75),max(5,len(labels)*.6))); im=ax.imshow(arr,vmin=0,vmax=1,cmap='viridis'); ax.set_title('Pairwise mNN (populations may differ; see CSV)'); ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right'); ax.set_yticks(range(len(labels)),labels); fig.colorbar(im,ax=ax,label='mNN'); fig.tight_layout(); fig.savefig(self.out/'E1_heatmap.png',dpi=150); plt.close(fig)
        # Genuine factorial subset: same facts in table/narrative and pixel/token views.
        def pick(a,b):
            s=z[((z.view_a==a)&(z.view_b==b))|((z.view_a==b)&(z.view_b==a))];return float(s.mnn.iloc[0]) if len(s) else np.nan
        self.write('E1_format_modality',[{'contrast':'native_visual_vs_rendered_table','mnn':pick('visual','rendered_table')},{'contrast':'table_pixels_vs_tokens','mnn':pick('rendered_table','table')},{'contrast':'description_pixels_vs_tokens','mnn':pick('rendered_description','description')},{'contrast':'format_at_pixels','mnn':pick('rendered_table','rendered_description')},{'contrast':'format_at_tokens','mnn':pick('table','description')}])
    def E2(self):
        df=self.write('E2_layers',self.geometry(self.readouts))
        if df.empty:return
        z=df[(df.standardized==False)&df.readout.str.startswith('decoder:')&df.readout.str.endswith(':last')].copy(); z['layer']=z.readout.str.split(':').str[1].astype(int); z['pair']=z.view_a+' / '+z.view_b; z['relative_depth']=z.layer/max(1,z.layer.max())
        z.to_csv(self.out/'E2_decoder_profiles.csv',index=False)
        # Limit chart clutter; complete data remain in CSV.
        p=z[z.view_a.eq('visual')|z.view_b.eq('visual')]; self.plot(p.sort_values('layer'),'layer','mnn','E2_layer_profiles','pair')
    def E3(self):
        """Difference-in-differences over exactly the same question instances."""
        ro=self.chosen(); results=[]
        if not ro:self.write('E3_question',results);return
        for a,b in combinations(self.views,2):
            for subset in ('all','sufficient','insufficient'):
                pop=[r for r in self.analysis_q if subset=='all' or (subset=='sufficient' and {a,b}<=set(r['q'].get('sufficient',[]))) or (subset=='insufficient' and bool({a,b}&set(r['q'].get('insufficient',[]))))]
                # Restrict to a common population across all four core conditions.
                pop=[r for r in pop if all(self.s.vector(r['id'],v,ro,c,r['qid'] if c!='content' else '') is not None for v,c in [(a,'content'),(b,'content'),(a,'qa'),(b,'qa'),(b,'mismatch'),(b,'mismatch_content')])]
                for task in ['all']+sorted({r['q'].get('task','unknown') for r in pop}):
                    rs=pop if task=='all' else [r for r in pop if r['q'].get('task','unknown')==task]
                    if len(rs)<4:continue
                    vals={}
                    for name,ca,cb in [('matched_content','content','content'),('mismatch_content','content','mismatch_content'),('matched_qa','qa','qa'),('mismatch_qa','qa','mismatch')]:
                        r=self.calc(rs,a,b,ro,ca=ca,cb=cb); vals[name]=r
                    if any(v is None for v in vals.values()):continue
                    for metric in ('mnn','cka','debiased_cka','cknna','rsa'):
                        v={k:r[metric] for k,r in vals.items()}; delta=v['matched_qa']-v['mismatch_qa']-v['matched_content']+v['mismatch_content']
                        results.append({'view_a':a,'view_b':b,'subset':subset,'task':task,'metric':metric,'n':len(rs),'readout':ro,**v,'delta':delta})
                    # Additional controls use their own matched subsets; report n explicitly.
                    for name,ca,cb,vb in [('paraphrase','qa','paraphrase',b),('shuffled_question','qa','shuffled_question',b),('question_only','qa','question_only','question')]:
                        r=self.calc(rs,a,vb,ro,ca=ca,cb=cb)
                        if r: results.append({'view_a':a,'view_b':b,'subset':subset,'task':task,'metric':name,'n':r['n'],'readout':ro,'delta':np.nan,'control_mnn':r['mnn']})
        df=self.write('E3_question',results)
        if not df.empty:
            z=df[(df.metric=='mnn')&(df.task=='all')&(df.subset=='all')].copy(); z['pair']=z.view_a+' / '+z.view_b; self.plot(z,'pair','delta','E3_controlled_question_effect',kind='bar')
    def E4(self):
        """Independent-gallery, pre-answer local alignment vs held-out correctness."""
        ro=self.chosen(); records=[]; perf=[]; numeric=self.cfg.get('numeric_tolerance',False)
        if not ro:self.write('E4_samples',[]);return
        for r in self.qrows:
            for v in self.views+['question']:
                meta=self.s.metadata(r['id'],v,'question_only' if v=='question' else 'qa',r['qid']); a=meta.get('answer'); correct,score=evaluate(a,r['q']['answers'],numeric)
                if correct is not None: perf.append({'id':r['id'],'source':r['source'],'qid':r['qid'],'split':r['split'],'view':v,'task':r['q'].get('task'),'correct':correct,'anls':score,'answer':a,'cer':min(edit_distance(final_answer(a),ref)/max(1,len(norm(ref))) for ref in r['q']['answers']) if r['q'].get('task')=='transcription' else None})
        p=self.write('E4_answers',perf)
        if not p.empty:self.write('E4_accuracy',p.groupby(['split','view','task'],dropna=False).agg(n=('correct','size'),accuracy=('correct','mean'),anls=('anls','mean'),cer=('cer','mean')).reset_index())
        for a,b in combinations(self.views,2):
            for task in sorted({r['q'].get('task','unknown') for r in self.qrows}):
                # One gallery question per source avoids over-weighting a single document.
                candidates=[r for r in self.qrows if r['split']=='gallery' and r['q'].get('task','unknown')==task]
                gx,gy,kept=self.s.paired(candidates,a,b,ro,ca='qa',cb='qa');
                if len(kept)<4:continue
                unique={}; idx=[]
                for i,r in enumerate(kept):
                    if r['source'] not in unique:unique[r['source']]=1;idx.append(i)
                if len(idx)<4:continue
                gx,gy=gx[idx],gy[idx]
                test=[r for r in self.qrows if r['split']=='test' and r['q'].get('task','unknown')==task]
                x,y,rs=self.s.paired(test,a,b,ro,ca='qa',cb='qa');
                if not rs:continue
                scores=gallery_overlap(x,y,gx,gy,self.k)
                for i,r in enumerate(rs):
                    q=r['q']; ma=self.s.metadata(r['id'],a,'qa',r['qid']);mb=self.s.metadata(r['id'],b,'qa',r['qid']);mq=self.s.metadata(r['id'],'question','question_only',r['qid'])
                    ca,sa=evaluate(ma.get('answer'),q['answers'],numeric);cb,sb=evaluate(mb.get('answer'),q['answers'],numeric);cq,_=evaluate(mq.get('answer'),q['answers'],numeric)
                    if ca is None or cb is None:continue
                    # Only known task-equivalent pairs support confirmatory consistency.
                    sufficient={a,b}<=set(q.get('sufficient',[])); insufficient=bool({a,b}&set(q.get('insufficient',[])))
                    cosine=float(np.dot(x[i],y[i])/(np.linalg.norm(x[i])*np.linalg.norm(y[i])+1e-12)) if x.shape[1]==y.shape[1] else np.nan
                    records.append({'id':r['id'],'qid':r['qid'],'source':r['source'],'task':task,'view_a':a,'view_b':b,'alignment':scores[i],'gallery_n':len(gx),'correct_a':ca,'correct_b':cb,'anls_a':sa,'anls_b':sb,'consistency':int(equal(final_answer(ma['answer']),final_answer(mb['answer']),numeric)),'sufficiency':'sufficient' if sufficient else 'insufficient' if insufficient else 'unknown','question_only_correct':cq,'confidence':ma.get('confidence'),'tokens':ma.get('tokens'),'cosine':cosine,'reference_correct':cb,'ocr_quality':q.get('ocr_quality'),'question_length':len(q['text'].split()),'document_length':len(r['views'][a]['value']) if r['views'][a]['kind']=='text' else None})
        df=self.write('E4_samples',records); summary=[]; bins=[]
        if not df.empty:
            for (a,b,t,suff),g in df.groupby(['view_a','view_b','task','sufficiency']):
                for outcome in ('correct_a','correct_b','consistency'):
                    if outcome=='consistency' and suff=='insufficient':continue
                    g2=g[np.isfinite(g.alignment)].copy(); yy=g2[outcome].to_numpy(); score=g2.alignment.to_numpy(); vals=np.column_stack([yy,score]); ci=bootstrap(vals,g2.source,lambda z:auc(z[:,0],z[:,1]),self.repeats,self.seed) if len(g2) else [np.nan,np.nan]
                    row=dict(view_a=a,view_b=b,task=t,sufficiency=suff,outcome=outcome,n=len(g2),sources=g2.source.nunique(),auroc=auc(yy,score),ci_low=ci[0],ci_high=ci[1])
                    for base in ('confidence','cosine','question_only_correct','tokens','reference_correct'):
                        if base=='reference_correct' and outcome!='correct_a':continue # no target leakage baseline
                        base_score=pd.to_numeric(g2[base],errors='coerce').to_numpy(float)
                        row['auc_'+base]=auc(yy,base_score)
                        valid=np.isfinite(base_score)&np.isfinite(score)
                        if base in ('cosine','confidence') and valid.sum()>3:
                            comparison=np.column_stack([yy[valid],score[valid],base_score[valid]])
                            delta=lambda z:auc(z[:,0],z[:,1])-auc(z[:,0],z[:,2])
                            bounds=bootstrap(comparison,g2.source.to_numpy()[valid],delta,self.repeats,self.seed)
                            row['delta_auc_'+base]=delta(comparison);row['delta_ci_low_'+base]=bounds[0];row['delta_ci_high_'+base]=bounds[1]
                    summary.append(row)
                    if len(g2)>4:
                        g2['bin']=pd.qcut(g2.alignment,5,duplicates='drop');
                        for i,(_,h) in enumerate(g2.groupby('bin',observed=True)):bins.append({'pair':a+' / '+b,'task':t,'sufficiency':suff,'outcome':outcome,'bin':i,'n':len(h),'mean_alignment':h.alignment.mean(),'rate':h[outcome].mean()})
        self.write('E4_auroc',summary); z=self.write('E4_quantiles',bins)
        if not z.empty:self.plot(z[z.outcome=='correct_a'].groupby('bin',as_index=False).rate.mean(),'bin','rate','E4_accuracy_by_alignment_quantile')
    def E6(self):
        ro=self.chosen(); out=[]; sample=[]
        if ro:
            for v in self.views:
                for ref in ('operation','program','evidence','rationale','qa_reference'):
                    for task in sorted({r['q'].get('task','unknown') for r in self.analysis_q}):
                        pop=[r for r in self.analysis_q if r['q'].get('task','unknown')==task]; x,y,rs=self.s.paired(pop,v,ref,ro,ca='qa',cb='reason')
                        if len(rs)<4:continue
                        m=linear_alignment(x,y,self.k); loc=m['local'].copy(); out.append(self.summary(m,rs,view=v,reference=ref,task=task,readout=ro))
                        for r,score in zip(rs,loc):
                            pred=self.s.metadata(r['id'],v,'qa',r['qid']).get('answer'); correct,_=evaluate(pred,r['q']['answers'],self.cfg.get('numeric_tolerance',False)); sample.append({'id':r['id'],'qid':r['qid'],'source':r['source'],'view':v,'reference':ref,'task':task,'alignment':score,'correct':correct,'generated_output':pred})
        df=self.write('E6_alignment',out); p=self.write('E6_samples',sample)
        if not df.empty:self.plot(df.groupby('reference',as_index=False).mnn.mean(),'reference','mnn','E6_reasoning_alignment',kind='bar')
        if not p.empty:self.write('E6_correct_vs_wrong',p.groupby(['view','reference','task','correct'],dropna=False).alignment.agg(['mean','count']).reset_index())
    def E7(self):
        out=[]
        for r in self.analysis_rows:
            p=r.get('perturbation');
            if not p:continue
            for ro in self.readouts:
                if not ro.startswith('decoder:') or not ro.endswith(':last'):continue
                vs=[self.s.vector(r['id'],v,ro,'edit','edit') for v in ('original','positive','negative')]
                if any(v is None for v in vs):continue
                x,a,b=vs
                def dist(a,b):return float(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
                pos,neg=dist(x,a),dist(x,b); answers=[self.s.metadata(r['id'],v,'edit','edit').get('answer') for v in ('original','positive','negative')]; correctness=[evaluate(a,p['answers'][v],True)[0] for a,v in zip(answers,('original','positive','negative'))]
                out.append({'id':r['id'],'source':r['source'],'task':p.get('task'),'origin':p.get('origin','provided'),'pixel_rmse_positive':p.get('pixel_rmse',{}).get('positive'),'pixel_rmse_negative':p.get('pixel_rmse',{}).get('negative'),'readout':ro,'positive_distance':pos,'negative_distance':neg,'margin':neg-pos,'ranking':float(neg>pos)+.5*float(neg==pos),'correct_original':correctness[0],'correct_positive':correctness[1],'correct_negative':correctness[2],'answer_original':answers[0],'answer_positive':answers[1],'answer_negative':answers[2]})
        df=self.write('E7_perturbations',out)
        if not df.empty:
            z=df.groupby('readout',as_index=False).agg(ranking=('ranking','mean'),margin=('margin','mean'),positive_distance=('positive_distance','mean'),negative_distance=('negative_distance','mean'),n=('ranking','size')); z['layer']=z.readout.str.split(':').str[1].astype(int); self.write('E7_summary',z)
            a=pd.to_numeric(df.pixel_rmse_positive,errors='coerce');b=pd.to_numeric(df.pixel_rmse_negative,errors='coerce'); matched=df[(a>0)&(b>0)&(a/b>=.5)&(a/b<=2.)]
            self.write('E7_magnitude_matched',matched.groupby('readout',as_index=False).agg(n=('ranking','size'),ranking=('ranking','mean'),margin=('margin','mean')) if len(matched) else [])
            self.plot(z.sort_values('layer'),'layer','ranking','E7_semantic_sensitivity')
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
