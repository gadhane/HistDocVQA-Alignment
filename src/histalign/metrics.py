"""Alignment metrics on matched sample geometry, with explicit degenerate cases.
No cross-coordinate-space comparison is required for geometry metrics.
"""
from collections import Counter
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
from .util import digest

NAN=float('nan')

def cosine_kernel(x):
    z=normalize(np.asarray(x,dtype=np.float64)); return z@z.T

def standardize(x):
    x=np.asarray(x,dtype=np.float64); sd=x.std(0); return (x-x.mean(0))/np.where(sd>1e-8,sd,1)

def center(k): return k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()

def ucenter(k):
    """U-centering for unbiased HSIC; undefined for n <= 3."""
    k=k.copy(); n=len(k); np.fill_diagonal(k,0)
    s=k.sum(0); k=k-s[None,:]/(n-2)-s[:,None]/(n-2)+s.sum()/((n-1)*(n-2)); np.fill_diagonal(k,0); return k

def ratio(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/den) if den>1e-12 else NAN

def knn(k,n):
    """Stable ordering for ties. Report tie rates separately; exclude self."""
    a=k.copy(); np.fill_diagonal(a,-np.inf)
    return np.argsort(-a,axis=1,kind='stable')[:,:n]

def local_overlap(a,b):
    return np.array([len(set(x)&set(y))/len(x) for x,y in zip(a,b)])

def tie_rate(k,n):
    if n>=len(k)-1: return 0.
    a=k.copy(); np.fill_diagonal(a,-np.inf); vals=np.sort(a,axis=1)[:,::-1]; return float(np.isclose(vals[:,n-1],vals[:,n]).mean())

def masked_hsic(a,b):
    """Diagonal-corrected estimator used by Huh et al. (2024), including
    directed masks. Compute trace and matrix-product sums in O(N²), not O(N³).
    Reference: https://github.com/minyoungg/platonic-rep/blob/main/metrics.py
    """
    a=a.copy(); b=b.copy(); n=len(a)
    np.fill_diagonal(a,0); np.fill_diagonal(b,0)
    return (np.sum(a*b.T)+a.sum()*b.sum()/((n-1)*(n-2))-2*np.dot(a.sum(0),b.sum(1))/(n-2))/(n*(n-3))

def alignment(K,L,k=10):
    """CKNNA uses the published masked, diagonal-corrected HSIC construction.
    Neural inputs use unit-normalized kernels for neighbor metrics. Global
    linear CKA is calculated separately on raw/standardized features.
    """
    n=len(K)
    if n<4 or K.shape!=L.shape or not np.isfinite(K).all() or not np.isfinite(L).all(): return {}
    k=min(k,n-1); a=knn(K,k); b=knn(L,k); local=local_overlap(a,b)
    # Constant geometry has no meaningful neighborhoods despite deterministic ties.
    idx=np.triu_indices(n,1); valid=np.std(K[idx])>1e-10 and np.std(L[idx])>1e-10
    C,D=center(K),center(L); ma=np.zeros_like(K,dtype=bool); mb=ma.copy(); ma[np.arange(n)[:,None],a]=True; mb[np.arange(n)[:,None],b]=True
    chance=k/(n-1); mean=float(local.mean()) if valid else NAN
    h1=masked_hsic(K*ma,K*ma); h2=masked_hsic(L*mb,L*mb); common=ma&mb
    cknna=masked_hsic(K*common,L*common)/np.sqrt(h1*h2) if valid and h1>1e-12 and h2>1e-12 and k>=2 else NAN
    return {'n':n,'k':k,'mnn':mean,'adjusted_mnn':(mean-chance)/(1-chance) if chance<1 else NAN,
            'cknna':float(cknna),'cka':ratio(C,D) if valid else NAN,'debiased_cka':ratio(ucenter(K),ucenter(L)) if valid else NAN,
            'rsa':float(spearmanr(K[idx],L[idx]).statistic) if valid else NAN,'tie_rate_a':tie_rate(K,k),'tie_rate_b':tie_rate(L,k),'local':local if valid else np.full(n,np.nan)}

def kernels(x,y,standardized=False):
    """Paired kernels built once per population: cosine kernels (mNN, CKNNA, RSA) and
    linear Gram matrices (CKA). Nulls and jackknife then only index these, O(N^2) per draw."""
    if standardized: x,y=standardize(x),standardize(y)
    a=np.asarray(x,dtype=np.float64); b=np.asarray(y,dtype=np.float64)
    return cosine_kernel(a),cosine_kernel(b),a@a.T,b@b.T

def kernel_alignment(K,L,G=None,H=None,k=10):
    """alignment() plus linear CKA from Gram matrices; without them CKA stays kernel-based."""
    m=alignment(K,L,k)
    if m and G is not None: m['cka']=ratio(center(G),center(H)); m['debiased_cka']=ratio(ucenter(G),ucenter(H))
    return m

def permuted_alignment(x,y,perms,k=10,standardized=False):
    """Alignment of x with y[p] for each permutation p (shuffled-pairing null draws)."""
    K,L,G,H=kernels(x,y,standardized); out=[]
    for p in perms:
        ix=np.ix_(p,p); out.append(kernel_alignment(K,L[ix],G,H[ix],k))
    return out

def linear_alignment(x,y,k=10,standardized=False):
    return kernel_alignment(*kernels(x,y,standardized),k)

JACKKNIFE_METRICS=('cknna','cka','debiased_cka','rsa')

def jackknife(K,L,G,H,groups,k=10,blocks=20,seed=42):
    """Grouped delete-a-block jackknife over sources: SE and normal 95% CI for the smooth
    global metrics. Whole sources are deleted, never duplicated: a bootstrap would add
    duplicate points that become each other's neighbours and inflate kernel similarity.
    mNN is excluded (not smooth in the sample); it keeps its source-bootstrap CI.
    """
    keys=np.unique(groups); B=min(blocks,len(keys))
    full=kernel_alignment(K,L,G,H,k)
    if B<2 or not full: return {}
    block=dict(zip(keys,np.random.default_rng(seed).permutation(len(keys))%B)); bid=np.array([block[g] for g in groups]); est=[]
    for b in range(B):
        keep=np.flatnonzero(bid!=b); ix=np.ix_(keep,keep)
        est.append(kernel_alignment(K[ix],L[ix],None if G is None else G[ix],None if H is None else H[ix],k))
    out={}
    for name in JACKKNIFE_METRICS:
        v=np.array([m.get(name,NAN) for m in est],float)
        if np.isfinite(v).all() and np.isfinite(full.get(name,NAN)):
            se=float(np.sqrt((B-1)/B*((v-v.mean())**2).sum())); out.update({name+'_se':se,name+'_ci_low':full[name]-1.96*se,name+'_ci_high':full[name]+1.96*se})
    return out

def gallery_overlap(x,y,gx,gy,k):
    """Per-query local alignment against a fixed, independent gallery."""
    if len(gx)<2: return np.full(len(x),np.nan)
    k=min(k,len(gx)-1); A=normalize(x)@normalize(gx).T; B=normalize(y)@normalize(gy).T
    a=np.argsort(-A,axis=1,kind='stable')[:,:k]; b=np.argsort(-B,axis=1,kind='stable')[:,:k]
    result=local_overlap(a,b); result[(A.std(1)<1e-10)|(B.std(1)<1e-10)]=np.nan; return result

def wl_features(g,iterations=2):
    """Directed edge-labelled WL subtree counts, invariant to node IDs."""
    labels={str(k):str(v) for k,v in g['nodes'].items()}; counts=Counter(labels.values()); edges=g['edges']
    for _ in range(iterations):
        adj={k:[] for k in labels}
        for a,b,r in edges:
            a,b=str(a),str(b)
            if a in adj and b in adj: adj[a].append(('out',r,labels[b])); adj[b].append(('in',r,labels[a]))
        labels={k:digest([v,sorted(adj[k])]) for k,v in labels.items()}; counts.update(labels.values())
    return counts

def reference_kernel(refs):
    """PSD reference kernels: normalized count vectors or RBF on numeric descriptors.
    Text uses character trigrams; exact normalized edit distance is separately available for RSA.
    Layout uses normalized spatial occupancy, not a reading-order oracle.
    """
    kinds={r['kind'] for r in refs}
    if len(kinds)!=1: raise ValueError('Mixed reference types')
    kind=next(iter(kinds)); features=[]
    for r in refs:
        v=r['value']
        if kind=='graph': features.append(wl_features(v))
        elif kind=='set': features.append(Counter(map(str,v)))
        elif kind=='text':
            s=' '.join(str(v).lower().split()); features.append(Counter(s[i:i+3] for i in range(max(0,len(s)-2))))
        elif kind=='layout':
            bins=np.zeros((8,8)); w,h=r.get('size',[1,1])
            for box in v:
                if len(box)==4: x=(box[0]+box[2])/2; y=(box[1]+box[3])/2
                elif len(box)==8: x=np.mean(box[::2]); y=np.mean(box[1::2])
                else: continue
                bins[min(7,max(0,int(y/h*8))),min(7,max(0,int(x/w*8)))]+=1
            features.append(dict(enumerate(bins.ravel())))
        elif kind=='vector': features.append(np.asarray(v,float))
        else: raise ValueError(f'Unsupported reference kind {kind}')
    if kind=='vector':
        x=standardize(np.stack(features)); D=squareform(pdist(x,'sqeuclidean')); med=np.median(D[D>0]) if np.any(D>0) else 1.; return np.exp(-D/med)
    from sklearn.feature_extraction import DictVectorizer
    x=DictVectorizer().fit_transform([{str(k):v for k,v in f.items()} for f in features]); x=normalize(x); return (x@x.T).toarray()

def auc(y,s):
    y=np.asarray(y); s=np.asarray(s); keep=np.isfinite(s)&np.isfinite(y); y,s=y[keep],s[keep]
    return float(roc_auc_score(y,s)) if len(np.unique(y))==2 else NAN
