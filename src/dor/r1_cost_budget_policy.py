"""R1 CHG007: research-only, one supplemental observation per case.
Integer resource units and explicitly assumed loss per unit. No LIVE execution.
"""
import numpy as np

def maximize_net_gain(ids, gains, costs, budget, loss_per_unit=.1, allowed=None):
    """Exact multiple-choice knapsack for predicted net loss reduction.

    Skipping each case is always feasible. Each gain must be estimated from
    admissible source/calibration evidence, never from a held-out outcome.
    Costs and budget are integer resource units, not measured economic costs.
    Ties prefer lower total spend, then deterministic input-ID/action ordering.
    Returns selected actions, actual spend and predicted net gain.
    """
    ids=list(ids)
    names=sorted(gains)
    if not names or not ids or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids):
        raise ValueError("invalid case IDs or action set")
    if type(budget) is not int or budget<0 or set(names)!=set(costs) or any(type(costs[a]) is not int or costs[a]<=0 for a in names):
        raise ValueError("positive integer action costs and nonnegative integer budget required")
    if not np.isfinite(loss_per_unit) or loss_per_unit<0:
        raise ValueError("invalid assumed loss per unit")
    order=sorted(range(len(ids)),key=ids.__getitem__)
    g=np.column_stack([np.asarray(gains[a],float) for a in names])
    if g.shape!=(len(ids),len(names)) or not np.isfinite(g).all():
        raise ValueError("invalid predicted gains")
    if allowed is None:
        mask=np.ones_like(g,dtype=bool)
    else:
        if set(allowed)!=set(names):
            raise ValueError("availability actions mismatch")
        mask=np.column_stack([np.asarray(allowed[a]) for a in names])
        if mask.shape!=g.shape or mask.dtype!=bool:
            raise ValueError("availability must be a Boolean array per action")
    w=np.array([costs[a] for a in names],int)
    cap=min(budget,len(ids)*int(w.max()))
    # Research-sized DP; fail explicitly on an excessive allocation.
    if len(ids)*(cap+1)>5_000_000:
        raise ValueError("research budget table too large")
    v=g-w*loss_per_unit
    dp=np.full(cap+1,-np.inf);dp[0]=0.
    back=np.zeros((len(ids),cap+1),np.int32)
    for k,i in enumerate(order):
        nxt=dp.copy()
        for a,price in enumerate(w):
            if not mask[i,a] or v[i,a]<=0 or price>cap:
                continue
            cand=dp[:cap+1-price]+v[i,a]
            better=cand>nxt[price:]+1e-12
            nxt[price:][better]=cand[better]
            back[k,price:][better]=a+1
        dp=nxt
    # Exact spent-unit states, favor lower spend on ties.
    best=float(np.max(dp))
    spent=int(np.flatnonzero(dp>=best-1e-12)[0]);b=spent;chosen={}
    for k in range(len(ids)-1,-1,-1):
        a=int(back[k,b])-1
        if a>=0:
            chosen[ids[order[k]]]=names[a];b-=int(w[a])
    assert b==0 and spent==sum(costs[a] for a in chosen.values()) and spent<=budget
    objective=float(sum(g[ids.index(i),names.index(a)]-costs[a]*loss_per_unit for i,a in chosen.items()))
    assert abs(objective-best)<=1e-9*max(1.,abs(best))
    return {"actions":dict(sorted(chosen.items())),"spend_units":spent,"predicted_net_gain":objective}
