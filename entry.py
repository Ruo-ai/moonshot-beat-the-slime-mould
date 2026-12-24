"""Railway design: candidate-graph selection with greedy coverage,
detour/bridge repair and prune cycles (multi-start, fixed targets).
Reads city.json {people, peaks}, writes network.json {nodes, links, peaks}.
Deterministic; numpy/scipy only.
"""
import json,sys,math,heapq
import numpy as np
from scipy.spatial import Delaunay,cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra,minimum_spanning_tree
from scipy.spatial.distance import cdist

def build_nodes(people,peaks,grid=2.0,bin_km=2.0):
    P=np.array(peaks,float); X=np.array(people,float); total=X[:,2].sum()
    nodes=[p for p in P]
    def far(p,d):
        A=np.array(nodes); return np.hypot(A[:,0]-p[0],A[:,1]-p[1]).min()>=d
    # 2km bin centroids
    bins={}
    for x,y,pop in X:
        k=(math.floor((x+30)/bin_km),math.floor((y+30)/bin_km))
        bins.setdefault(k,[0,0,0]); b=bins[k]; b[0]+=x*pop; b[1]+=y*pop; b[2]+=pop
    cand=[]
    for sx,sy,pop in bins.values():
        if pop>0.0008*total: cand.append((pop,sx/pop,sy/pop))
    for pop,x,y in sorted(cand,reverse=True):
        if far((x,y),0.9): nodes.append([x,y])
    # triangular grid over populated area
    tree=cKDTree(X[:,:2])
    row=0; y=-30.0
    while y<=30.01:
        x=-30.0+(grid/2 if row%2 else 0)
        while x<=30.01:
            idx=tree.query_ball_point([x,y],2.2)
            if idx and X[idx,2].sum()>0.0012*total and far((x,y),0.9):
                nodes.append([x,y])
            x+=grid
        y+=grid*0.866; row+=1
    return np.array(nodes,float)

def build_edges(nodes,peaks_n=50):
    n=len(nodes); eset=set()
    try:
        tri=Delaunay(nodes)
        for t in tri.simplices:
            for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
                eset.add((min(a,b),max(a,b)))
    except Exception: pass
    tree=cKDTree(nodes); d,idx=tree.query(nodes,k=min(9,n))
    for i in range(n):
        for j,dd in zip(idx[i][1:],d[i][1:]):
            if dd<=4.5: eset.add((min(i,int(j)),max(i,int(j))))
    # long direct links between peaks (detour shortcuts / cycle closures)
    for i in range(min(peaks_n,n)):
        for j in range(i+1,min(peaks_n,n)):
            if math.dist(nodes[i],nodes[j])<=18: eset.add((i,j))
    # ensure connectivity via MST over all nodes (long edges allowed)
    M=minimum_spanning_tree(cdist(nodes,nodes)).tocoo()
    for a,b in zip(M.row,M.col): eset.add((min(int(a),int(b)),max(int(a),int(b))))
    edges=sorted(eset); L=np.array([math.dist(nodes[a],nodes[b]) for a,b in edges])
    return edges,L

class Solver:
    def __init__(self,people,peaks,cov_t=0.80,det_t=1.30,cut_t=0.025,grid=2.0):
        self.X=np.array(people,float); self.total=self.X[:,2].sum(); self.np=len(peaks)
        self.cov_t,self.det_t,self.cut_t=cov_t+0.012,det_t+0.06,cut_t*2.2  # internal all-50-peak proxies
        self.nodes=build_nodes(people,peaks,grid=grid)
        self.edges,self.L=build_edges(self.nodes)
        self.n=len(self.nodes); self.m=len(self.edges)
        self.adj=[[] for _ in range(self.n)]
        for ei,(a,b) in enumerate(self.edges):
            self.adj[a].append((b,ei)); self.adj[b].append((a,ei))
        # edge -> cells within 1km (sample segment every .25km, cells within1 of samples approx; exact point-seg for candidates)
        tree=cKDTree(self.X[:,:2]); self.ecells=[]
        for (a,b) in self.edges:
            p,q=self.nodes[a],self.nodes[b]; cand=set()
            steps=max(2,int(math.dist(p,q)/0.5)+1)
            for t in np.linspace(0,1,steps):
                cand.update(tree.query_ball_point(p+(q-p)*t,1.05))
            if cand:
                idx=np.array(sorted(cand)); A=self.X[idx,:2]; v=q-p; vv=v@v
                tt=np.clip(((A-p)@v)/vv,0,1) if vv>0 else np.zeros(len(idx))
                dist=np.hypot(*(A-(p+tt[:,None]*v)).T)
                idx=idx[dist<=1.0]
            else: idx=np.array([],dtype=int)
            self.ecells.append(idx)
        self.innet=np.zeros(self.m,bool); self.cover_count=np.zeros(len(self.X),int)
        self.covered=0.0; self.length=0.0
        self.active=np.zeros(self.n,bool)
    def add_edge(self,ei):
        if self.innet[ei]: return
        self.innet[ei]=True; self.length+=self.L[ei]
        a,b=self.edges[ei]; self.active[a]=self.active[b]=True
        idx=self.ecells[ei]
        if len(idx):
            new=idx[self.cover_count[idx]==0]; self.covered+=self.X[new,2].sum(); self.cover_count[idx]+=1
    def remove_edge(self,ei):
        if not self.innet[ei]: return
        self.innet[ei]=False; self.length-=self.L[ei]
        idx=self.ecells[ei]
        if len(idx):
            self.cover_count[idx]-=1
            lost=idx[self.cover_count[idx]==0]; self.covered-=self.X[lost,2].sum()
    def coverage(self): return self.covered/self.total
    def peak_dist(self):
        rows=[];cols=[];data=[]
        for ei in np.where(self.innet)[0]:
            a,b=self.edges[ei]; rows+=[a,b]; cols+=[b,a]; data+=[self.L[ei]]*2
        G=csr_matrix((data,(rows,cols)),shape=(self.n,self.n))
        return dijkstra(G,directed=False,indices=list(range(self.np)))
    def detour(self,D=None):
        if D is None: D=self.peak_dist()
        P=self.nodes[:self.np]; vals=[]
        for i in range(self.np):
            for j in range(i+1,self.np):
                vals.append(D[i,j]/math.dist(P[i],P[j]))
        return float(np.mean(vals)),D
    def bridges_vuln(self):
        # returns (vuln_km, set of bridge edge idx, comp id per node in bridge-contracted, held peaks)
        adj=[[] for _ in range(self.n)]
        eidx=list(np.where(self.innet)[0])
        for ei in eidx:
            a,b=self.edges[ei]; adj[a].append((b,ei)); adj[b].append((a,ei))
        disc=[-1]*self.n; low=[0]*self.n; bridges=[]; timer=0
        for s in range(self.n):
            if disc[s]!=-1 or not adj[s]: continue
            disc[s]=low[s]=timer; timer+=1; stack=[(s,-1,iter(adj[s]))]
            while stack:
                u,pe,it=stack[-1]; adv=False
                for v,ei in it:
                    if ei==pe: continue
                    if disc[v]==-1:
                        disc[v]=low[v]=timer; timer+=1; stack.append((v,ei,iter(adj[v]))); adv=True; break
                    else: low[u]=min(low[u],disc[v])
                if not adv:
                    stack.pop()
                    if stack:
                        p=stack[-1][0]; low[p]=min(low[p],low[u])
                        if low[u]>disc[p]: bridges.append(pe)
        brset=set(bridges)
        # components without bridges
        adj2=[[] for _ in range(self.n)]
        for ei in eidx:
            if ei in brset: continue
            a,b=self.edges[ei]; adj2[a].append(b); adj2[b].append(a)
        part=[-1]*self.n; comp=0
        for s in range(self.n):
            if part[s]!=-1 or not adj[s]: continue
            stack=[s]; part[s]=comp
            while stack:
                u=stack.pop()
                for v in adj2[u]:
                    if part[v]==-1: part[v]=comp; stack.append(v)
            comp+=1
        held=[0]*comp
        for i in range(self.np): held[part[i]]+=1
        tadj=[[] for _ in range(comp)]
        for ei in bridges:
            a,b=self.edges[ei]; tadj[part[a]].append((part[b],ei)); tadj[part[b]].append((part[a],ei))
        vuln=0.0; vuln_edges=set(); visited=[False]*comp
        for s in range(comp):
            if visited[s]: continue
            order=[]; stack=[s]; visited[s]=True; parent={s:-1}; pe={}
            while stack:
                u=stack.pop(); order.append(u)
                for v,ei in tadj[u]:
                    if not visited[v]:
                        visited[v]=True; parent[v]=u; pe[v]=ei; stack.append(v)
            total=sum(held[u] for u in order); below={u:held[u] for u in order}
            for u in reversed(order):
                p=parent[u]
                if p>=0:
                    below[p]+=below[u]
                    if 0<below[u]<total:
                        vuln+=self.L[pe[u]]; vuln_edges.add(pe[u])
        return vuln,brset,part,held,tadj
    def metrics(self):
        det,D=self.detour(); vuln,_,_,_,_=self.bridges_vuln()
        return {"length":round(float(self.length),1),"cov":round(float(self.coverage()),4),
                "detour":round(det,4),"cut":round(float(vuln/self.length) if self.length else 1,4),"vuln_km":round(float(vuln),1)}
    def feasible(self,mt=None):
        mt=mt or self.metrics()
        return mt["cov"]>=self.cov_t and mt["detour"]<=self.det_t and mt["cut"]<=self.cut_t
    # ---- construction ----
    def backbone(self):
        # metric closure MST over peaks using candidate graph shortest paths
        rows=[];cols=[];data=[]
        for ei,(a,b) in enumerate(self.edges):
            rows+=[a,b]; cols+=[b,a]; data+=[self.L[ei]]*2
        G=csr_matrix((data,(rows,cols)),shape=(self.n,self.n))
        D,pred=dijkstra(G,directed=False,indices=list(range(self.np)),return_predecessors=True)
        M=minimum_spanning_tree(D[:,:self.np]).tocoo()
        edge_index={e:i for i,e in enumerate(self.edges)}
        for a,b in zip(M.row,M.col):
            # path a -> b using pred[a]
            cur=int(b)
            while cur!=int(a) and cur>=0:
                p=int(pred[a,cur])
                if p<0: break
                ei=edge_index.get((min(p,cur),max(p,cur)))
                if ei is not None: self.add_edge(ei)
                cur=p
    def dist_to_network(self):
        # multi-source dijkstra on candidate graph from active nodes, with predecessor edge
        dist=np.full(self.n,np.inf); prev_e=np.full(self.n,-1); prev_n=np.full(self.n,-1)
        pq=[]
        for i in np.where(self.active)[0]:
            dist[i]=0; heapq.heappush(pq,(0,int(i)))
        while pq:
            d,u=heapq.heappop(pq)
            if d>dist[u]+1e-9: continue
            for v,ei in self.adj[u]:
                nd=d+self.L[ei]
                if nd<dist[v]-1e-9:
                    dist[v]=nd; prev_e[v]=ei; prev_n[v]=u; heapq.heappush(pq,(nd,v))
        return dist,prev_e,prev_n
    def add_path_to(self,node,prev_e,prev_n):
        cur=node; added=[]
        while prev_e[cur]>=0:
            ei=int(prev_e[cur]); 
            if not self.innet[ei]: added.append(ei)
            cur=int(prev_n[cur])
        for ei in added: self.add_edge(ei)
        return added
    def greedy_coverage(self):
        it=0
        while self.coverage()<self.cov_t and it<400:
            it+=1
            dist,prev_e,prev_n=self.dist_to_network()
            best=None
            # evaluate candidate edges not in network: gain / (connection cost + len)
            for ei,(a,b) in enumerate(self.edges):
                if self.innet[ei]: continue
                idx=self.ecells[ei]
                if not len(idx): continue
                gain=self.X[idx[self.cover_count[idx]==0],2].sum()
                if gain<=0: continue
                cost=min(dist[a],dist[b])+self.L[ei]
                if not np.isfinite(cost): continue
                ratio=gain/max(cost,0.3)
                if best is None or ratio>best[0]: best=(ratio,ei,a if dist[a]<=dist[b] else b)
            if best is None: break
            _,ei,near=best
            self.add_path_to(near,prev_e,prev_n); self.add_edge(ei)
    def repair(self):
        for rounds in range(300):
            mt=self.metrics()
            if mt["detour"]<=self.det_t and mt["cut"]<=self.cut_t: break
            vuln,brset,part,held,tadj=self.bridges_vuln()
            D=self.peak_dist(); P=self.nodes[:self.np]
            straight=np.array([[math.dist(P[i],P[j]) if i!=j else 1 for j in range(self.np)] for i in range(self.np)])
            base_det=np.mean([D[i,j]/straight[i,j] for i in range(self.np) for j in range(i+1,self.np)])
            # bridge tree parent for vuln elimination estimate: for candidate edge (a,b) both active,
            # cycle covers bridges on path part[a]-part[b] in bridge tree; compute via BFS parent each round (comp small)
            comp_n=len(held)
            best=None
            # precompute all-pairs in bridge tree: path vuln km
            # BFS from each comp that contains peaks or is endpoint comp
            from collections import deque
            def path_vuln(s,t):
                if s==t: return 0.0
                par={s:(-1,0.0)}; dq=deque([s])
                while dq:
                    u=dq.popleft()
                    if u==t: break
                    for v,ei in tadj[u]:
                        if v not in par:
                            # vuln if bridge separates peaks: approx check held sides later; use length if ei in vuln set unknown here
                            par[v]=(u,self.L[ei]); dq.append(v)
                if t not in par: return 0.0
                tot=0.0; cur=t
                while par[cur][0]>=0:
                    tot+=par[cur][1]; cur=par[cur][0]
                return tot
            need_cut=max(0.0,mt["cut"]-self.cut_t); need_det=max(0.0,mt["detour"]-self.det_t)
            for ei,(a,b) in enumerate(self.edges):
                if self.innet[ei] or not (self.active[a] and self.active[b]): continue
                # detour improvement exact via D
                # newdist i,j <= min(Dij, D[i,a]+L+D[b,j], D[i,b]+L+D[a,j])
                Da=D[:,a]; Db=D[:,b]
                alt=np.minimum(Da[:,None]+self.L[ei]+Db[None,:],Db[:,None]+self.L[ei]+Da[None,:])
                newD=np.minimum(D[:,:self.np],alt)
                vals=[newD[i,j]/straight[i,j] for i in range(self.np) for j in range(i+1,self.np)]
                det_gain=max(0.0,base_det-float(np.mean(vals)))
                pv=path_vuln(part[a],part[b]) if need_cut>0 else 0.0
                # score: normalized progress per km
                score=0.0
                if need_cut>0: score+= (pv/max(self.length,1))/need_cut
                if need_det>0: score+= det_gain/need_det
                if score<=0: continue
                ratio=score/max(self.L[ei],0.3)
                if best is None or ratio>best[0]: best=(ratio,ei)
            if best is None:
                # try adding path to inactive node that creates cycle? fallback: add shortest non-net edge between active
                break
            self.add_edge(best[1])
    def prune(self):
        improved=True; passes=0
        while improved and passes<6:
            improved=False; passes+=1
            # order edges by unique coverage per km ascending
            cand=[]
            for ei in np.where(self.innet)[0]:
                idx=self.ecells[ei]
                uniq=self.X[idx[self.cover_count[idx]==1],2].sum() if len(idx) else 0
                cand.append((uniq/max(self.L[ei],0.3),ei))
            cand.sort()
            for _,ei in cand:
                if not self.innet[ei]: continue
                # quick coverage check
                idx=self.ecells[ei]
                uniq=self.X[idx[self.cover_count[idx]==1],2].sum() if len(idx) else 0
                if (self.covered-uniq)/self.total < self.cov_t: continue
                before=self.metrics()
                self.remove_edge(ei)
                # reject if removal strands any network edge outside peak component
                adj=[[] for _ in range(self.n)]
                for ej in np.where(self.innet)[0]:
                    a,b=self.edges[ej]; adj[a].append(b); adj[b].append(a)
                seen={0}; stack=[0]
                while stack:
                    u=stack.pop()
                    for v in adj[u]:
                        if v not in seen: seen.add(v); stack.append(v)
                if any(self.edges[ej][0] not in seen for ej in np.where(self.innet)[0]):
                    self.add_edge(ei); continue
                mt=self.metrics()
                ok=(np.isfinite(mt["detour"]) and mt["cov"]>=min(self.cov_t,before["cov"]-0.001)
                    and mt["detour"]<=max(self.det_t,before["detour"]+0.004)
                    and mt["cut"]<=max(self.cut_t,before["cut"]+0.004))
                if not ok:
                    self.add_edge(ei)
                else:
                    improved=True
    def solve(self):
        self.backbone()
        self.greedy_coverage()
        self.repair()
        if self.coverage()<self.cov_t:
            self.greedy_coverage(); self.repair()
        for cyc in range(4):
            self.prune()
            if self.feasible(): break
            self.repair()
            if self.coverage()<self.cov_t: self.greedy_coverage()
        return self.output()
    def output(self):
        # keep only main component nodes, remap; peaks first indices preserved order mapping
        used=np.where(self.innet)[0]
        nodeset=set()
        for ei in used:
            a,b=self.edges[ei]; nodeset.add(a); nodeset.add(b)
        for i in range(self.np): nodeset.add(i)
        order=list(range(self.np))+sorted(nodeset-set(range(self.np)))
        remap={old:new for new,old in enumerate(order)}
        return {"nodes":[self.nodes[i].tolist() for i in order],
                "links":[[remap[self.edges[ei][0]],remap[self.edges[ei][1]]] for ei in used],
                "peaks":[remap[i] for i in range(self.np)]}


TARGETS=[(0.76,1.32,0.012),(0.75,1.32,0.012),(0.74,1.31,0.010)]

def solve_city(people,peaks):
    best=None; fallback=None
    for cov,det,cut in TARGETS:
        s=Solver(people,peaks,cov,det,cut)
        net=s.solve(); mt=s.metrics()
        if fallback is None: fallback=(mt["length"],net)
        if mt["cov"]>=0.755 and mt["detour"]<=1.43 and mt["cut"]<=0.09:
            if best is None or mt["length"]<best[0]: best=(mt["length"],net)
    return (best or fallback)[1]

if __name__=="__main__":
    city=json.load(open(sys.argv[1]))
    net=solve_city(city["people"],city["peaks"])
    json.dump(net,open(sys.argv[2],"w"))
