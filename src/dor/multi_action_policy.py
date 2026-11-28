"""Research-only, multiclass cost-sensitive offline supplemental-observation policy."""
import numpy as np

def cost_matrix(n):
    if n < 2: raise ValueError('at least two classes')
    L=np.full((n,n),2.); np.fill_diagonal(L,0.)
    L[0,1:]=1.; L[1:,0]=5.
    return L

def decide(p,L):
    p=np.asarray(p,float); L=np.asarray(L,float)
    if p.ndim!=2 or L.shape!=(p.shape[1],p.shape[1]) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1) or not np.isfinite(L).all() or (L<0).any(): raise ValueError('invalid scores or loss')
    return (p@L).argmin(axis=1)

def _cells(p):
    p=np.asarray(p,float)
    return list(zip(p.argmax(axis=1),np.minimum(3,(p.max(axis=1)*4).astype(int))))

class GainEstimator:
    """Empirical OOF loss improvement with shrinkage, conditioned only on initial scores."""
    def fit(self,p,additional,y,L,shrink=5.):
        p=np.asarray(p); y=np.asarray(y,int); self.L=np.asarray(L); a=decide(p,L)
        if len(y)!=len(a) or (y<0).any() or (y>=p.shape[1]).any() or shrink<=0: raise ValueError('invalid source labels/shrinkage')
        self.prior={}; self.table={}; cells=_cells(p)
        for name,q in additional.items():
            b=decide(q,L)
            if len(b)!=len(a): raise ValueError('unpaired source scores')
            g=L[y,a]-L[y,b]; self.prior[name]=float(g.mean()); self.table[name]={}
            for cell in set(cells):
                mask=np.array([x==cell for x in cells]); self.table[name][cell]=float((g[mask].sum()+shrink*self.prior[name])/(mask.sum()+shrink))
        return self
    def predict(self,p):
        decide(p,self.L); cells=_cells(p)
        return {name:np.array([self.table[name].get(c,v) for c in cells]) for name,v in self.prior.items()}

def allocate(p,ids,gains,cost,budget,policy='gain',seed=7):
    """At most one group per case. Equal unit-cost budget for fixed-count comparisons."""
    p=np.asarray(p,float); names=sorted(gains); ids=list(ids)
    if p.ndim!=2 or not isinstance(budget,(int,np.integer)) or not names or len(ids)!=len(p) or len(set(ids))!=len(ids) or not 0<=budget<=len(p) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1): raise ValueError('invalid budget, scores or IDs')
    if set(cost)!=set(names) or len(set(cost.values()))!=1 or any(not np.isfinite(x) or x<0 for x in cost.values()): raise ValueError('equal nonnegative action cost required')
    G=np.column_stack([np.asarray(gains[n],float)-cost[n] for n in names]);
    if G.shape!=(len(p),len(names)) or not np.isfinite(G).all(): raise ValueError('invalid gain')
    if policy in ('gain','positive'):
        act=G.argmax(axis=1); value=G.max(axis=1)
    elif policy=='uncertainty':
        act=np.zeros(len(p),int); value=1-p.max(axis=1) # fixed group, uncertainty ordering
    elif policy.startswith('fixed:'):
        act=np.full(len(p),names.index(policy.split(':',1)[1])); value=1-p.max(axis=1)
    elif policy=='random':
        rng=np.random.default_rng(seed); act=rng.integers(len(names),size=len(p)); value=rng.random(len(p))
    else: raise ValueError('unknown policy')
    order=sorted(range(len(ids)),key=lambda i:(-value[i],ids[i]));
    return {ids[i]:names[act[i]] for i in order[:budget] if policy!='positive' or value[i]>0}
