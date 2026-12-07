"""Dataset adapters and deterministic, annotation-derived views.
Canonical JSONL is the contract for local/licensed releases. No synthetic data is
silently substituted for real data. Images stay on disk; manifests store paths.
"""
from collections import defaultdict
import csv
import io
import re
import textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .util import canonical, digest, read_json, read_jsonl, source_split, write_jsonl, LOG

def text(s): return {"kind":"text", "value":str(s)}
def image(p): return {"kind":"image", "value":str(Path(p).resolve())}
def question(qid, q, answers, task="unknown", **extra):
    return {"id":str(qid), "text":str(q), "answers":[str(a) for a in (answers if isinstance(answers,list) else [answers])], "task":task, **extra}

def instance(id, source, views, questions, refs, **extra):
    return dict(id=str(id), source=str(source), views=views, questions=questions, references=refs, **extra)

def render_text(s, path):
    """Render exact serialization; wrap rather than silently crop text."""
    font=ImageFont.truetype("DejaVuSansMono.ttf", 19)
    lines=[line for r in s.splitlines() for line in (textwrap.wrap(r, 85, replace_whitespace=False, drop_whitespace=False) or [''])]
    im=Image.new('RGB',(1100, max(110,40+25*len(lines))), 'white')
    ImageDraw.Draw(im).multiline_text((20,20),'\n'.join(lines),font=font,fill='black',spacing=3)
    im.save(path)

def table_refs(rows):
    # Exact field associations and a schema-independent numeric distribution.
    flat=[f'{r[0]}|{rows[0][j]}|{v}' for r in rows[1:] if r for j,v in enumerate(r[1:],1) if j<len(rows[0])]
    nums=[]
    for r in rows[1:]:
        for v in r[1:]:
            try: nums.append(float(v.replace(',','').rstrip('%')))
            except (ValueError,AttributeError): pass
    return {"fields":{"kind":"set","value":flat}, **({"numeric_distribution":{"kind":"vector","value": [float(x) for x in np.quantile(nums,[0,.25,.5,.75,1])]+[float(len(nums))]}} if nums else {})}

def table_views(rows, folder, ident):
    out=io.StringIO(); csv.writer(out).writerows(rows); s=out.getvalue().strip()
    narrative='\n'.join('; '.join(f'{h}: {v}' for h,v in zip(rows[0],r))+'.' for r in rows[1:])
    p=folder/f'{ident}-table.png'; render_text(s,p)
    p2=folder/f'{ident}-narrative.png'; render_text(narrative,p2)
    return {'table':text(s),'rendered_table':image(p),'description':text(narrative),'rendered_description':image(p2)}

def edit_magnitudes(views):
    # Compare identical-size raster renderings; record nuisance magnitude, not claim perfect matching.
    load=lambda n:np.asarray(Image.open(views[n]['value']).convert('RGB'),dtype=np.float32)/255; x=load('original')
    return {n:float(np.sqrt(np.mean((x-load(n))**2))) for n in views if n!='original'}

def chart_edits(rows, folder, ident):
    """E7 controlled subset: only unique max and two-column numeric tables.
    All three images are rendered with the same renderer (no native vs synthetic confound).
    """
    if len(rows)<3 or any(len(r)!=2 for r in rows): return None
    labels=[r[0] for r in rows[1:]]
    try: vals=np.array([float(r[1].replace(',','')) for r in rows[1:]])
    except ValueError: return None
    if not np.all(np.isfinite(vals)) or len(set(labels))!=len(labels) or (vals==vals.max()).sum()!=1: return None
    if len(vals)>20 or np.ptp(vals)==0: return None
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # negative: swap max and min (answer changes). irrelevant: swap min and the largest
    # non-max value, a semantic edit of similar size that leaves the answer unchanged.
    alt=vals.copy(); i=int(vals.argmax()); j=int(vals.argmin()); alt[i],alt[j]=alt[j],alt[i]
    rest=[int(x) for x in np.argsort(vals) if x!=i]; edits=[('original',vals,'#326ca8'),('positive',vals,'#b17f35'),('negative',alt,'#326ca8')]
    if len(rest)>=2 and vals[rest[0]]!=vals[rest[-1]]:
        irr=vals.copy(); irr[rest[0]],irr[rest[-1]]=irr[rest[-1]],irr[rest[0]]; edits.append(('irrelevant',irr,'#326ca8'))
    views={}
    for name,v,color in edits:
        p=folder/f'{ident}-edit-{name}.png'
        fig,ax=plt.subplots(figsize=(6,4)); ax.bar(labels,v,color=color); ax.set_ylim(min(0,vals.min()*1.1),max(0,vals.max()*1.1)+1e-6); ax.tick_params(axis='x',rotation=35); fig.tight_layout(); fig.savefig(p,dpi=120); plt.close(fig)
        views[name]=image(p)
    return {'views':views,'question':f'Which {rows[0][0]} has the highest {rows[0][1]}?','answers':{'original':[labels[i]],'positive':[labels[i]],'negative':[labels[j]],**({'irrelevant':[labels[i]]} if 'irrelevant' in views else {})},'task':'argmax','origin':'deterministic source-table re-render', 'pixel_rmse':edit_magnitudes(views)}

def chart_family(name):
    """ChartQA source: Pew (numeric file names), Statista two_col / multi_col, or OECD."""
    return 'pew' if name[0].isdigit() else 'oecd' if name.startswith('OECD') else '_'.join(name.split('_')[:2])

def balanced(names, key, seed):
    """Seeded shuffle inside each group, then round-robin across groups, so any prefix
    (prepare() stops at `limit`) covers every group equally until a small one runs out."""
    groups=defaultdict(list)
    for n in sorted(names): groups[key(n)].append(n)
    rng=np.random.default_rng(seed); order=[list(rng.permutation(groups[g])) for g in sorted(groups)]
    return [n for row in zip(*[o+[None]*(max(map(len,order))-len(o)) for o in order]) for n in row if n is not None]

def chartqa(spec, folder):
    # Official ChartQA archive: split/png, split/tables, split/*_human.json, *_augmented.json.
    # Human-written questions come first (they are the harder, reported subset); charts are
    # drawn by balanced() over source families unless `sample: sorted` is given.
    root=Path(spec['root']); base=root/spec.get('split','test'); qs=defaultdict(list)
    files=sorted(base.glob('*.json'),key=lambda f:('human' not in f.stem,f.name))
    for path in files:
        if not any(t in path.stem for t in ('human','augmented')): continue
        for i,r in enumerate(read_json(path)):
            # Task = question origin (human / augmented), ChartQA's own reporting split.
            qs[r['imgname']].append(question(f'{path.stem}:{i}',r['query'],r['label'],r.get('type',path.stem.split('_')[-1])))
    if not qs: raise ValueError(f'No ChartQA QA annotations found in {base}')
    names=sorted(qs) if spec.get('sample')=='sorted' else balanced(qs,chart_family,spec.get('seed',0))
    for name in names:
        questions=qs[name]; p=base/'png'/name; t=base/'tables'/(Path(name).stem+'.csv')
        if not (p.exists() and t.exists()): LOG.warning('Missing matched chart/table %s',name); continue
        rows=list(csv.reader(t.open(encoding='utf-8-sig')))
        if len(rows)<2: continue
        ident=digest(name)[:16]; views={'visual':image(p),**table_views(rows,folder,ident)}
        # Original QA sufficiency is not assumed for every chart/table question.
        yield instance(name,name,views,questions,table_refs(rows),perturbation=chart_edits(rows,folder,ident),stratum=f'{len(rows[0])}-columns',family=chart_family(name))

def gqa(spec, folder):
    graphs=read_json(spec['graphs']); qs=defaultdict(list)
    for qid,r in read_json(spec['questions']).items():
        prog=r.get('semantic',[]); ops=[s.get('operation','') for s in prog]
        # GQA semantic programs include arguments/dependencies; keep separate from final answers.
        grounded=[{k:s[k] for k in ('operation','argument','dependencies') if k in s} for s in prog]
        qs[str(r['imageId'])].append(question(qid,r['question'],r['answer'],r.get('types',{}).get('semantic','unknown'),operation=ops,program=grounded))
    for id,questions in sorted(qs.items()):
        p=Path(spec['images'])/f'{id}.jpg'; g=graphs.get(id)
        if not p.exists() or not g: continue
        objects=g['objects']; triples=[]; labels=[]
        for oid,o in objects.items():
            labels.append(o['name'])
            for rel in o.get('relations',[]):
                target=objects.get(str(rel['object']))
                if target: triples.append([o['name'],rel['name'],target['name']])
        # Keep directed labelled edges for a WL-style reference.
        graph={'nodes':{k:v['name'] for k,v in objects.items()},'edges':[[k,str(r['object']),r['name']] for k,v in objects.items() for r in v.get('relations',[]) if str(r['object']) in objects]}
        yield instance(id,id,{'visual':image(p),'graph':text(canonical(objects)),'description':text('\n'.join(' '.join(t) for t in triples) or ', '.join(labels))},questions,{'objects':{'kind':'set','value':labels},'relations':{'kind':'graph','value':graph}})

def docvqa(spec, folder):
    # Official/local QA JSON plus OCR files. Paths and release-specific OCR parsing are explicit.
    raw=read_json(spec['questions']); records=raw.get('data',[]) if isinstance(raw,dict) else raw
    grouped=defaultdict(list)
    for r in records: grouped[r['image']].append(r)
    for img,rs in grouped.items():
        p=Path(spec['root'])/img
        if not p.exists(): raise FileNotFoundError(p)
        ocr=Path(spec['ocr'])/(Path(img).stem+'.json'); words=[]; boxes=[]
        if ocr.exists():
            o=read_json(ocr)
            if 'words' in o:
                words=o['words']; boxes=o.get('boxes',o.get('bounding_boxes',[]))
            else:
                # Azure OCR releases have recognitionResults/readResults and line words.
                pages=o.get('recognitionResults',o.get('analyzeResult',{}).get('readResults',[]))
                for page in pages:
                    for line in page.get('lines',[]):
                        for w in line.get('words',[]): words.append(w['text']); boxes.append(w.get('boundingBox',[]))
        views={'visual':image(p)}; refs={}
        if words:
            views['ocr']=text(' '.join(words)); refs['text']={'kind':'text','value':' '.join(words)}
        if boxes:
            views['layout']=text(canonical(list(zip(words,boxes)))); refs['layout']={'kind':'layout','value':boxes,'size':list(Image.open(p).size)}
        if spec.get('rerun_ocr'):
            import pytesseract
            views['ocr_rerun']=text(pytesseract.image_to_string(Image.open(p)))
        yield instance(img,rs[0].get('ucsf_document_id',rs[0].get('docId',img)),views,[question(r['questionId'],r['question'],r.get('answers',[]),str(r.get('question_types','unknown'))) for r in rs if r.get('answers')],refs)

def manifest(spec, folder):
    # For historical/metro/FinQA/etc releases use a normalized manifest, never infer missing labels.
    path=Path(spec['path']); rows=read_jsonl(path)
    for r in rows:
        def resolve(v):
            if v['kind']=='image': v['value']=str((path.parent/v['value']).resolve())
        for v in r['views'].values(): resolve(v)
        if r.get('perturbation'):
            for v in r['perturbation']['views'].values(): resolve(v)
        yield r

def demo(spec, folder):
    """Synthetic software-test fixture only; not a scientific dataset."""
    rng=np.random.default_rng(spec.get('seed',42))
    for i in range(spec.get('limit',80)):
        vals=rng.choice(np.arange(5,100),3,replace=False); rows=[['category','value']]+[[c,str(v)] for c,v in zip('ABC',vals)]
        views=table_views(rows,folder,str(i)); edit=chart_edits(rows,folder,str(i)); views['visual']=edit['views']['original']; views['ocr']=text('A B C '+' '.join(map(str,vals)))
        q=question('max','Which category has the highest value?',[str('ABC'[int(vals.argmax())])],'argmax',operation=['lookup','argmax'],program={'operation':'argmax','values':vals.tolist()},evidence=rows,paraphrase='Identify the category with the greatest value.',sufficient=['visual','table','description','rendered_table','rendered_description'],insufficient=['ocr'])
        yield instance(str(i),str(i),views,[q],table_refs(rows),perturbation=edit)

def finqa(spec,folder):
    # FinQA official annotated JSON; preserve text around the table as full context.
    for r in read_json(spec['path']):
        qa=r.get('qa',{}); rows=[[str(x) for x in line] for line in r['table']]
        if not rows or 'exe_ans' not in qa:continue
        ident=str(r['id']); source=re.sub(r'-\d+$','',ident)
        views=table_views(rows,folder,digest(ident)[:16]); body='\n'.join(r.get('pre_text',[])+[views['table']['value']]+r.get('post_text',[]))
        p=folder/f'{digest(ident)[:16]}-context.png';render_text(body,p)
        views.update({'full_context':text(body),'rendered_context':image(p)})
        program=qa.get('program'); ops=re.findall(r'([a-zA-Z_]+)\(',program or '')
        q=question('0',qa['question'],qa['exe_ans'],'numeric',operation=ops,program=program,evidence=qa.get('gold_inds'),sufficient=['full_context','rendered_context'])
        yield instance(ident,source,views,[q],table_refs(rows))

def tabmwp(spec,folder):
    # PromptPG / TabMWP source JSON; worked solution is a reference rationale, not a program.
    raw=read_json(spec['path']); items=raw.items() if isinstance(raw,dict) else enumerate(raw)
    for id,r in items:
        table=r.get('table',''); body=(r.get('table_title') or '')+'\n'+str(table); ident=str(id)
        p=folder/f'{digest(ident)[:16]}-table.png'; render_text(body,p)
        qtext=r['question']; choices=r.get('choices') or []
        if choices:qtext+='\nChoices: '+'; '.join(map(str,choices))
        q=question('0',qtext,r['answer'],r.get('ques_type','numeric'),rationale=r.get('solution'),sufficient=['table','rendered_table'])
        yield instance(ident,digest(body),{'table':text(body),'rendered_table':image(p)},[q],{'text':{'kind':'text','value':body}})

def records(spec,folder):
    """IEHHR/Esposalles export adapter: JSONL with id, page_id, image,
    transcription and optional existing fields. Derives only unambiguous QA.
    The release-specific export is supplied locally, not fabricated here.
    """
    path=Path(spec['path'])
    for r in read_jsonl(path):
        trans=r.get('transcription',''); fields=r.get('fields',{}); id=str(r['id']); p=path.parent/r['image']; vs={'visual':image(p)}; refs={}; qs=[]
        if trans:
            vs['transcription']=text(trans);refs['text']={'kind':'text','value':trans}
            qs.append(question('transcription','Transcribe the complete record exactly.',trans,'transcription',sufficient=['visual','transcription']))
        if fields:
            vs['record']=text(canonical(fields));refs['fields']={'kind':'set','value':[f'{k}={v}' for k,v in fields.items()]}
            for k,v in sorted(fields.items()):
                if isinstance(v,(str,int,float)) and str(v).strip():qs.append(question('field:'+k,f'What is the recorded {k.replace("_"," ")}?',v,'field',sufficient=['record']))
        yield instance(id,r['page_id'],vs,qs,refs)

ADAPTERS={'chartqa':chartqa,'gqa':gqa,'docvqa':docvqa,'manifest':manifest,'demo':demo,'finqa':finqa,'tabmwp':tabmwp,'records':records}

def prepare(spec, out, seed):
    """Validate source IDs, split by source, preserve all view provenance."""
    folder=Path(out)/spec['name']; folder.mkdir(parents=True,exist_ok=True)
    rows=[]; seen=set(); limit=spec.get('limit',1000)
    for r in ADAPTERS[spec['adapter']]({'seed':seed,**spec},folder):
        if r['id'] in seen: raise ValueError(f'Duplicate instance {r["id"]}')
        seen.add(r['id']); r['dataset']=spec['name']; r['source']=str(r['source']); r['split']=source_split(r['source'],seed)
        if not r['views']: continue
        for v in r['views'].values():
            if v['kind']=='image' and not Path(v['value']).is_file(): raise FileNotFoundError(v['value'])
        # Stable sample order; no repeated questions silently included.
        ids=[q['id'] for q in r['questions']]
        if len(ids)!=len(set(ids)): raise ValueError(f'Duplicate QA id in {r["id"]}')
        r['questions']=r['questions'][:spec.get('questions_per_instance',3)]
        rows.append(r)
        if len(rows)>=limit: break
    if not rows: raise ValueError(f'No matched instances for {spec["name"]}')
    write_jsonl(folder/'instances.jsonl',rows); LOG.info('Prepared %s: %d instances, %d sources',spec['name'],len(rows),len({r['source'] for r in rows}))
    return rows
