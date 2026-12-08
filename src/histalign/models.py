"""Frozen inference adapters. HF imports are lazy so CPU analysis needs no torch.
The mock adapter is deliberately artificial and used only for software testing.
"""
import re
import numpy as np
from PIL import Image
from .util import LOG, digest

SUFFIX='Represent the information above.'
ANSWER_SUFFIX='Answer briefly using only the provided information. If unavailable, say unknown.'
# Bump MASK_VERSION whenever token masking, pooling or recorded metadata changes. Prompt text is hashed
# directly, so editing a suffix also invalidates cached features (see Cache.key).
MASK_VERSION=3
PROMPT_VERSION=digest([SUFFIX,ANSWER_SUFFIX,MASK_VERSION])[:16]

def prompt(view, q=None):
    content=[]
    if view:
        content.append({'type':'image','image':Image.open(view['value']).convert('RGB')} if view['kind']=='image' else {'type':'text','text':view['value']})
    content.append({'type':'text','text': ('\nQuestion: '+q+'\n'+ANSWER_SUFFIX) if q else '\n'+SUFFIX})
    return [{'role':'user','content':content}]

class Mock:
    """Deterministic CPU test embeddings, not an actual VLM or scientific result."""
    def __init__(self,spec): self.spec=spec
    def extract(self,view,q,generate):
        if view and view['kind']=='image':
            a=np.asarray(Image.open(view['value']).convert('RGB').resize((8,8)),dtype=np.float32).ravel()/255
            x=np.zeros(256,np.float32); x[:192]=a
        else:
            x=np.zeros(256,np.float32)
            for token in re.findall(r'\w+', (view or {}).get('value','').lower()): x[int(digest(token)[:8],16)%256]+=1
        if q:
            for t in q.lower().split(): x[int(digest(t)[:8],16)%256]+=.3
        # Stable random linear transforms create multiple readouts without learned weights.
        rng=np.random.default_rng(int(digest(self.spec['name'])[:8],16)); out={}
        for l in (0,2,4):
            v=x@rng.normal(size=(256,32)); v=v.astype('float32')
            for pool in ('content','last','question'):
                if pool=='question' and not q: continue
                if pool=='content' and not view: continue
                out[f'decoder:{l}:{pool}']=v
        # Deliberately non-oracle mock answers.
        ans='ABC'[int(digest([str(x.tolist()),q])[:8],16)%3] if generate else None
        masks={'content':int(bool(view)),'question':int(bool(q)),'last':1}
        return out,{'answer':ans,'tokens':len(q.split()) if q else 0,'confidence':None,'depth':4,'mask_counts':masks}

class HFVLM:
    """Standard Transformers image-text-to-text adapter (Qwen / HF InternVL).
    Uses native processor/chat template and decoder hidden states, with optional
    vision/projector hooks. One request at a time avoids padding and GPU OOM.
    """
    def __init__(self,spec):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch=torch; self.spec=spec
        model_id=spec['id']; rev=spec.get('revision','main'); trust=spec.get('trust_remote_code',False)
        self.processor=AutoProcessor.from_pretrained(model_id,revision=rev,trust_remote_code=trust)
        self.device=spec.get('device','cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(spec.get('seed',42))
        dtype=getattr(torch,spec.get('dtype','bfloat16' if self.device.startswith('cuda') else 'float32'))
        self.model=AutoModelForImageTextToText.from_pretrained(model_id,revision=rev,trust_remote_code=trust,torch_dtype=dtype,attn_implementation=spec.get('attention','sdpa')).to(self.device).eval()
        self.model.requires_grad_(False)
        self.tokenizer=self.processor.tokenizer
        # Reasoning checkpoints open with <think>: their first-token probability measures nothing.
        self.thinking=spec.get('thinking','thinking' in model_id.lower())
        self.think_end=self.tokenizer.convert_tokens_to_ids('</think>') if '</think>' in self.tokenizer.get_vocab() else None
        self.modules=dict(self.model.named_modules()); self.captures={}
        self.hooks=[]
        # Hook names can be configured explicitly. Never invent absent readouts.
        for label,candidates in {'vision':['model.visual.blocks','model.vision_tower','model.vision_model','vision_model','model.vision_tower.vision_model'], 'connector':['model.visual.merger','model.multi_modal_projector','multi_modal_projector','model.mlp1','model.multi_modal_projector.linear_2']}.items():
            names=spec.get('hooks',{}).get(label,candidates)
            if isinstance(names,str): names=[names]
            for n in names:
                if n in self.modules:
                    module=self.modules[n]
                    if isinstance(module,torch.nn.ModuleList): module=module[-1]
                    self.hooks.append(module.register_forward_hook(self._hook(label))); LOG.info('Hook %s: %s',label,n); break
            else: LOG.warning('No %s hook for %s; decoder readouts remain available',label,model_id)
    def _hook(self,label):
        def hook(module, inputs, output):
            # Keep only pooled float32 output, never a full activation cache.
            if hasattr(output,'last_hidden_state'): output=output.last_hidden_state
            if isinstance(output,(tuple,list)): output=output[0]
            if self.torch.is_tensor(output) and output.ndim>=2:
                self.captures[label+':0:content']=output.detach().float().reshape(-1,output.shape[-1]).mean(0).cpu().numpy()
        return hook
    def _inputs(self,view,q):
        # Most HF VLMs support multimodal chat templates. Build actual pixel inputs explicitly.
        messages=prompt(view,q)
        chat=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        self._chat=chat
        images=[c['image'] for c in messages[0]['content'] if c['type']=='image']
        kwargs={'text':[chat],'return_tensors':'pt'}
        if images:
            max_pixels=self.spec.get('max_pixels',1024*1024)
            for im in images:
                if im.width*im.height>max_pixels:
                    scale=(max_pixels/(im.width*im.height))**.5; im.thumbnail((max(1,int(im.width*scale)),max(1,int(im.height*scale))))
            kwargs['images']=images
        # Resolution actually fed to the processor (after downscaling): an E4/E5 covariate.
        self._sizes=[list(im.size) for im in images]
        batch=self.processor(**kwargs).to(self.device)
        if batch['input_ids'].shape[-1]>self.spec.get('max_input_tokens',8192): raise ValueError('Input exceeds max_input_tokens; no silent truncation')
        return batch
    def _masks(self,ids,view,q):
        # Locate exact content spans in token sequence. Image placeholders are kept only
        # for content pooling; other special tokens (including chat tokens) are excluded.
        ids=ids.tolist(); tok=self.tokenizer; special=set(tok.all_special_ids)
        def locate(s):
            if not s:return []
            if getattr(tok,'is_fast',False):
                # The processor expands each image placeholder into many tokens, so the
                # re-tokenized chat is shorter than ids. Text after the image is aligned from
                # the end (shift) and accepted only if the whole tail matches exactly.
                enc=tok(self._chat,add_special_tokens=False,return_offsets_mapping=True); e=enc['input_ids']
                start=self._chat.rfind(s); end=start+len(s); shift=len(ids)-len(e)
                hits=[i for i,(a,b) in enumerate(enc['offset_mapping']) if b>a and b>start and a<end] if start>=0 else []
                if hits and shift>=0 and e[hits[0]:]==ids[hits[0]+shift:]: return [i+shift for i in hits]
            for candidate in (s,' '+s,'\n'+s):
                target=tok.encode(candidate,add_special_tokens=False)
                if not target: continue
                for i in range(len(ids)-len(target),-1,-1):
                    if ids[i:i+len(target)]==target: return list(range(i,i+len(target)))
            return []
        if view and view['kind']=='image':
            conf=self.model.config; image_ids={getattr(conf,n,None) for n in ('image_token_id','image_token_index','image_context_token_id')}
            for s in ('<|image_pad|>','<IMG_CONTEXT>','<image>'):
                tid=tok.convert_tokens_to_ids(s)
                if tid is not None and tid!=tok.unk_token_id: image_ids.add(tid)
            content=[i for i,t in enumerate(ids) if t in image_ids]
        else: content=locate(view['value']) if view else []
        question=locate(q) if q else []
        if view and view['kind']=='text': content=[i for i in content if ids[i] not in special]
        question=[i for i in question if ids[i] not in special]
        return {'content':content,'question':question,'last':[len(ids)-1]}
    def extract(self,view,q,generate):
        torch=self.torch; self.captures.clear(); batch=self._inputs(view,q); ids=batch['input_ids'][0]; masks=self._masks(ids,view,q)
        # An empty span silently drops that pooled readout, so the sample leaves every
        # analysis using it. Warn here; extraction summaries count these cases.
        for name,needed in (('content',view),('question',q)):
            if needed and not masks[name]: LOG.warning('Empty %s mask (%s)',name,(view or {}).get('kind','question'))
        with torch.inference_mode():
            # The top-level model returns all decoder hidden states; logits may be restricted
            # by logits_to_keep on supported architectures, but not assumed for all models.
            import inspect
            kw={'output_hidden_states':True,'use_cache':False,'return_dict':True}
            if 'logits_to_keep' in inspect.signature(self.model.forward).parameters: kw['logits_to_keep']=1
            result=self.model(**batch,**kw)
            hs=result.hidden_states
            if not hs: raise RuntimeError('No decoder hidden_states returned by checkpoint')
            depth=len(hs)-1; step=self.spec.get('layer_step',2); layers=sorted(set(range(0,depth+1,step))|{depth}); out=dict(self.captures)
            for l in layers:
                for name,idx in masks.items():
                    if idx: out[f'decoder:{l}:{name}']=hs[l][0,idx].float().mean(0).cpu().numpy()
            # Pre-answer confidence: next-token probability at the end of the prompt.
            conf=None if self.thinking else float(result.logits[0,-1].float().softmax(-1).max().cpu())
            del hs,result
            gen=self._generate(batch) if generate else {'answer':None,'answer_may_be_truncated':False}
        return out,{'tokens':int(ids.shape[0]),'confidence':conf,'depth':depth,'mask_counts':{k:len(v) for k,v in masks.items()},'image_size':self._sizes,**gen}

    def _generate(self,batch):
        """Greedy answer plus answer-token confidences. A logits processor keeps one scalar per
        step (greedy token log-prob under the decoding distribution) instead of full score tensors.
        answer_first_prob: first token after </think> (pre-answer for reasoning models).
        answer_logprob: mean over answer tokens; post-answer, hence a retrospective baseline.
        """
        from transformers import LogitsProcessor,LogitsProcessorList
        steps=[]
        class Record(LogitsProcessor):
            def __call__(self,input_ids,scores): steps.append(scores[0].float().log_softmax(-1).max()); return scores
        n=batch['input_ids'].shape[1]; limit=self.spec.get('max_new_tokens',128)
        with self.torch.inference_mode():
            gen=self.model.generate(**batch,max_new_tokens=limit,do_sample=False,logits_processor=LogitsProcessorList([Record()]))
        seq=gen[0,n:].tolist(); lp=self.torch.stack(steps).cpu().tolist()[:len(seq)] if steps else []
        start=max((i+1 for i,t in enumerate(seq) if t==self.think_end),default=0); special=set(self.tokenizer.all_special_ids)
        ans=[l for t,l in zip(seq[start:],lp[start:]) if t not in special]
        return {'answer':self.processor.batch_decode(gen[:,n:],skip_special_tokens=True)[0].strip(),'answer_may_be_truncated':len(seq)>=limit,
                'answer_first_prob':float(np.exp(ans[0])) if ans else None,'answer_logprob':float(np.mean(ans)) if ans else None}

    def generate_only(self,view,q):
        """Generate missing answers without recomputing cached feature readouts."""
        return self._generate(self._inputs(view,q))

class Encoder:
    """Independent frozen encoders for Setting A; no cross-space direct cosine."""
    def __init__(self,spec):
        import torch
        from transformers import AutoModel,AutoTokenizer,AutoImageProcessor
        self.torch=torch; self.spec=spec; self.device=spec.get('device','cuda' if torch.cuda.is_available() else 'cpu')
        self.model=AutoModel.from_pretrained(spec['id'],revision=spec.get('revision','main')).to(self.device).eval().requires_grad_(False)
        self.proc=(AutoImageProcessor if spec['backend']=='vision_encoder' else AutoTokenizer).from_pretrained(spec['id'],revision=spec.get('revision','main'))
    def extract(self,view,q,generate):
        if not view or q: raise ValueError('Independent encoders are content-only')
        if self.spec['backend']=='vision_encoder': b=self.proc(images=Image.open(view['value']).convert('RGB'),return_tensors='pt')
        elif self.spec.get('max_length'):
            # Fixed-length text towers (SigLIP: padded to 64 tokens in training); truncation recorded.
            n=len(self.proc(view['value'])['input_ids'])
            b=self.proc(view['value'],return_tensors='pt',padding='max_length',truncation=True,max_length=self.spec['max_length'])
        else: b=self.proc(view['value'],return_tensors='pt',truncation=False)
        b=b.to(self.device)
        with self.torch.inference_mode():
            model=self.model
            if self.spec.get('pooling')=='features':
                # Joint image–text space of a contrastive model (projection heads), not tower internals.
                f=model.get_image_features(**b) if self.spec['backend']=='vision_encoder' else model.get_text_features(**b)
                z=f[0].float().cpu().numpy(); tokens=n if self.spec.get('max_length') and self.spec['backend']=='text_encoder' else None
                return {'encoder:0:content':z},{'answer':None,'tokens':tokens,'truncated':bool(tokens and tokens>self.spec['max_length']),'confidence':None,'depth':0}
            if self.spec['backend']=='vision_encoder' and hasattr(model,'vision_model'): model=model.vision_model
            out=model(**b); h=out.last_hidden_state[0].float()
            if self.spec['backend']=='text_encoder':
                z=h[0].cpu().numpy() if self.spec.get('pooling','cls')=='cls' else h[b['attention_mask'][0].bool()].mean(0).cpu().numpy()
            else:
                cfg=getattr(model,'config',None); registers=getattr(cfg,'num_register_tokens',None)
                if registers is not None:h=h[1+registers:]
                z=h.mean(0).cpu().numpy()
        return {'encoder:0:content':z},{'answer':None,'tokens':len(h),'confidence':None,'depth':0}

def load_model(spec):
    return {'mock':Mock,'vlm':HFVLM,'vision_encoder':Encoder,'text_encoder':Encoder}[spec['backend']](spec)
