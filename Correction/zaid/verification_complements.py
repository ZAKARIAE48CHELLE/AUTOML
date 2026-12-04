import numpy as np, json, math
rng=np.random.default_rng(20261108)
out={}
# (a) doublons à k copies : P(au moins une copie en train ET une en test)
r=np.array([.70,.15,.15]); N=300_000
for k in (2,3,5):
    A=rng.choice(3,size=(N,k),p=r)
    sim=np.mean(((A==0).any(1))&((A==2).any(1)))
    th=1-(1-r[0])**k-(1-r[2])**k+r[1]**k
    out[f"doublons k={k} : simulé / théorique"]=(float(sim),float(th))
# (b) allocation : train, val par plus grands restes ; test = reste
def hamilton(ck,rs):
    t=ck*rs; b=np.floor(t).astype(int); rest=int(round(t.sum()))-b.sum()
    b[np.argsort(-(t-b))[:rest]]+=1; return b
worst=0; bad=0; T=20000
for _ in range(T):
    K=rng.integers(2,12); ck=rng.integers(5,2000,K)
    tr=hamilton(ck,.70); va=hamilton(ck,.15); te=ck-tr-va
    if (te<0).any(): bad+=1; continue
    worst=max(worst,float(np.max(np.abs(te-.15*ck))))
out["allocation : écart max |n_test,k - r_test n_k| sur 20000 tirages"]=worst
out["allocation : cas à effectif de test négatif"]=bad
# (c) DKW : taille d'échantillon et taux d'excès empirique
eps,delta=0.01,0.05
n=math.ceil(math.log(2/delta)/(2*eps**2)); out["DKW n pour eps=0,01 delta=0,05"]=n
ex=0; trials=2000
for _ in range(trials):
    u=np.sort(rng.random(n)); i=np.arange(1,n+1)
    D=max((i/n-u).max(),(u-(i-1)/n).max()); ex+= D>eps
out["DKW : fréquence empirique de dépassement (borne 0,05)"]=ex/trials
json.dump(out,open("verif_complements.json","w"),indent=1,ensure_ascii=False)
for k,v in out.items(): print(k,v)
R=json.load(open("verif_resultats.json")); print("nb contrôles d'exactitude:",len(R["exactitude"]),"| benchmarks:",len(R["benchmarks"]))
