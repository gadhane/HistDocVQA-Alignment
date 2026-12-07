"""CLI: prepare, extract, analyze or run. Model jobs share cache, not GPU memory.
Use distinct CUDA devices and model filters to parallelize independent workers.
"""
import argparse
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
import yaml
# Shared Hugging Face cache (projects/hf_cache) unless HF_HOME is set; must precede any HF import.
_shared=Path(__file__).resolve().parents[3]/'hf_cache'
if _shared.is_dir(): os.environ.setdefault('HF_HOME',str(_shared))
from .util import LOG, read_jsonl, write_json, digest, filehash
from .data import prepare
from .cache import Cache,plan,extract,identity
from .models import PROMPT_VERSION
from .store import Store
from .experiments import Experiments
from .aggregate import compare_checkpoints, independent_encoders

ALL=[f'E{i}' for i in range(8)]

def selected(stage, explicit):
    if explicit:return list(dict.fromkeys(explicit.upper().split(',')))
    return {'core':ALL[:5],'extended':ALL[5:],'all':ALL}[stage]

def resolve_model(spec,root):
    """Resolve immutable Hub commit before cache use; reuse pinned resolution offline."""
    spec=dict(spec)
    versions={}
    for pkg in ('torch','transformers','numpy','pillow'):
        try:versions[pkg]=version(pkg)
        except PackageNotFoundError:pass
    spec['runtime_versions']=versions
    if spec['backend']=='mock':return spec
    p=Path(root)/'model_revisions'/f'{spec["name"]}.json'
    if Path(spec['id']).is_dir():
        base=Path(spec['id']); files=sorted(x for x in base.rglob('*') if x.is_file() and x.suffix in ('.json','.safetensors','.bin','.model','.py'))
        spec['local_hash']=digest([(str(x.relative_to(base)),filehash(x)) for x in files]);return spec
    rev=spec.get('revision','main')
    if len(rev)==40:return spec
    from .util import read_json
    if p.exists():
        saved=read_json(p)
        if saved.get('id')==spec['id'] and saved.get('requested_revision')==rev:spec['revision']=saved['resolved'];return spec
    from huggingface_hub import HfApi
    sha=HfApi().model_info(spec['id'],revision=rev).sha
    if not sha:raise RuntimeError('Cannot resolve immutable model revision')
    write_json(p,{'id':spec['id'],'requested_revision':rev,'resolved':sha});spec['revision']=sha;return spec

def provenance():
    """Code, prompt and hardware identity so every result maps to the exact code that made it."""
    def git(*a):
        try: return subprocess.run(['git',*a],cwd=Path(__file__).parent,capture_output=True,text=True,check=True).stdout.strip()
        except (OSError,subprocess.CalledProcessError): return None
    diff=git('diff','HEAD'); gpus=None
    try:
        import torch
        if torch.cuda.is_available(): gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError: pass
    # A dirty tree is recorded by diff hash; commit before confirmatory runs.
    return {'git_commit':git('rev-parse','HEAD'),'git_dirty_hash':digest(diff)[:16] if diff else None,'prompt_version':PROMPT_VERSION,'gpus':gpus}

def main(argv=None):
    p=argparse.ArgumentParser(prog='histalign',description=__doc__);p.add_argument('command',choices=['prepare','extract','analyze','run']);p.add_argument('--config',required=True);p.add_argument('--stage',choices=['core','extended','all'],default='core');p.add_argument('--experiments',help='Comma-separated E0,E1,... overrides stage');p.add_argument('--models',help='Comma-separated model names');p.add_argument('--datasets',help='Comma-separated dataset names');p.add_argument('--device',help='Override device for selected model workers');p.add_argument('--cache-only',action='store_true',help='Do not run missing GPU requests');p.add_argument('--force-prepare',action='store_true');p.add_argument('--run-id',default=None,help='Optional custom output folder name');args=p.parse_args(argv)
    started=time.time(); logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');cfg=yaml.safe_load(Path(args.config).read_text());exps=selected(args.stage,args.experiments)
    if not set(exps)<=set(ALL):p.error('Unknown experiment; choose E0–E7')
    root=Path(cfg.get('work_dir','work'));root.mkdir(parents=True,exist_ok=True);seed=cfg.get('seed',42); cfg['seed']=seed
    def filt(items,selection):
        if not selection:return items
        names=selection.split(',');found=[s for s in items if s['name'] in names]
        if len(found)!=len(set(names)):p.error('Unknown selection: '+selection)
        return found
    ds=filt(cfg['datasets'],args.datasets);specs=filt(cfg['models'],args.models);rows={};data_errors=[]
    for d in ds:
        path=root/'data'/d['name']/'instances.jsonl'
        try:
            if args.command=='prepare' or args.force_prepare or (args.command=='run' and not path.exists()):prepare(d,root/'data',seed)
            if not path.exists():raise FileNotFoundError(f'{path}; run prepare first')
            rows[d['name']]=read_jsonl(path)
        except Exception as e:
            LOG.error('Dataset %s unavailable: %s',d['name'],e);data_errors.append({'dataset':d['name'],'error':str(e)})
    write_json(root/'data_status.json',{'available':list(rows),'errors':data_errors})
    ds=[d for d in ds if d['name'] in rows]
    if args.command=='prepare' or not ds:return int(bool(data_errors))
    resolved=[];model_errors=[]
    for spec in specs:
        if args.device:spec={**spec,'device':args.device}
        try:resolved.append(resolve_model({**spec,'seed':seed},root))
        except Exception as e:
            LOG.error('Model %s unavailable: %s',spec['name'],e);model_errors.append({'model':spec['name'],'error':str(e)})
    if not resolved:
        write_json(root/'model_status.json',{'errors':model_errors});return 1
    specs=resolved;cache=Cache(root/'cache');tag=args.run_id or digest({'config':cfg,'models':[identity(s) for s in specs],'datasets':ds,'exps':exps,'manifests':{d['name']:filehash(root/'data'/d['name']/'instances.jsonl') for d in ds}})[:12]
    output=root/'results'/tag;output.mkdir(parents=True,exist_ok=True);write_json(output/'run_manifest.json',{'config':cfg,'models':specs,'datasets':ds,'experiments':exps,'python':sys.version,'platform':platform.platform(),'command':args.command,'run_id':tag,**provenance()})
    # E5 needs content readouts and optional QA even if E4 was not requested.
    plan_exps=list(set(exps)|({'E4'} if 'E5' in exps else set()))
    requests={d['name']:plan(rows[d['name']],plan_exps,root/'data'/d['name'],seed) for d in ds}
    def index(spec,d):return output/'indexes'/spec['name']/(d['name']+'.jsonl')
    stores={d['name']:{} for d in ds}; errors=data_errors+model_errors
    for spec in specs:
        model=None
        # All datasets for this checkpoint are processed while the model remains loaded.
        for d in ds:
            dn=d['name'];ip=index(spec,d)
            try:
                model=extract(spec,requests[dn],cache,ip,args.cache_only or args.command=='analyze',model)
                stores[dn][spec['name']]=Store(cache,ip)
            except Exception as e:LOG.exception('Extraction failed for %s / %s',spec['name'],dn);errors.append({'model':spec['name'],'dataset':dn,'error':str(e)})
        del model
        if spec['backend']!='mock' and args.command!='analyze' and not args.cache_only:
            import gc;gc.collect()
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()
    if args.command!='extract':
        for d in ds:
            dn=d['name'];local={**cfg,**d.get('analysis',{})}
            for spec in specs:
                if spec['name'] in stores[dn] and spec['backend'] in ('vlm','mock'):
                    status=Experiments(rows[dn],stores[dn][spec['name']],spec,local,output/dn/spec['name']).run(exps)
                    errors.extend({'model':spec['name'],'dataset':dn,'experiment':e,'error':v.get('reason')} for e,v in status.items() if v['status']=='error')
            if 'E5' in exps:compare_checkpoints(rows[dn],stores[dn],specs,local,output/dn/'comparison')
            if 'E1' in exps:independent_encoders(rows[dn],stores[dn],specs,local,output/dn/'comparison')
    write_json(output/'run_status.json',{'errors':errors,'cache_only':args.cache_only or args.command=='analyze','run_id':tag,'elapsed_seconds':round(time.time()-started,1)});LOG.info('Outputs: %s',output)
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
