"""Query-conditioned GIN node ranking, independent of six motif classes."""
import copy
import json
import math
import random
import time
from pathlib import Path
import networkx as nx
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool

MODEL_PATH = Path(__file__).resolve().parents[1]/'models'/'query_ranker.pt'


def graph_data(graph):
    nodes=list(graph)
    idx={n:i for i,n in enumerate(nodes)}
    edges=[(idx[a],idx[b]) for a,b in graph.edges()]
    edges += [(b,a) for a,b in edges.copy()]
    edge_index=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
    clustering=nx.clustering(graph)
    features=[[1.,math.log1p(graph.degree(n))/4,clustering[n]] for n in nodes]
    return Data(x=torch.tensor(features,dtype=torch.float).reshape(-1,3),edge_index=edge_index)


class QueryRanker(nn.Module):
    def __init__(self,hidden=24,layers=3):
        super().__init__()
        self.config=dict(hidden=hidden,layers=layers)
        self.input=nn.Linear(3,hidden)
        self.convs=nn.ModuleList([GINConv(nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,hidden)),train_eps=True) for _ in range(layers)])
        self.head=nn.Sequential(nn.Linear(hidden*3,48),nn.ReLU(),nn.Linear(48,1))

    def encode(self,data):
        x=self.input(data.x).relu()
        for layer in self.convs:
            x=layer(x,data.edge_index).relu()
        return x

    def forward(self,host,query):
        hx,qx=self.encode(host),self.encode(query)
        qglobal=torch.cat([global_mean_pool(qx,query.batch),global_max_pool(qx,query.batch)],dim=-1)
        return self.head(torch.cat([hx,qglobal[host.batch]],dim=-1)).squeeze(-1)

    @torch.no_grad()
    def rank(self,host,query):
        self.eval()
        if not host:
            return {}
        h=Batch.from_data_list([graph_data(host)])
        q=Batch.from_data_list([graph_data(query)])
        return dict(zip(host,self(h,q).sigmoid().tolist()))


def paired_dataset(seed,count):
    """Positive labels are the union of ALL exact matches, not just planted nodes."""
    rng=random.Random(seed)
    samples=[]
    for i in range(count):
        n=rng.randint(16,25)
        k=rng.randint(3,7)
        tree_rng=random.Random(seed*1000+i)
        query=nx.from_prufer_sequence([tree_rng.randrange(k) for _ in range(k-2)])
        for a in range(k):
            for b in range(a+1,k):
                if rng.random()<.18:
                    query.add_edge(a,b)
        host=nx.erdos_renyi_graph(n,rng.uniform(.045,.16),seed=seed*10000+i)
        planted=rng.sample(list(host),k)
        for a in range(k):
            for b in range(a+1,k):
                if host.has_edge(planted[a],planted[b]):
                    host.remove_edge(planted[a],planted[b])
                if query.has_edge(a,b):
                    host.add_edge(planted[a],planted[b])
        positives=set()
        for mapping in nx.algorithms.isomorphism.GraphMatcher(host,query).subgraph_isomorphisms_iter():
            positives.update(mapping.keys())
            if len(positives)==len(host):
                break
        h,q=graph_data(host),graph_data(query)
        h.y=torch.tensor([float(node in positives) for node in host])
        samples.append((h,q))
    return samples


def pair_batches(samples,batch_size=12):
    for offset in range(0,len(samples),batch_size):
        pairs=samples[offset:offset+batch_size]
        yield Batch.from_data_list([p[0] for p in pairs]),Batch.from_data_list([p[1] for p in pairs])


@torch.no_grad()
def assess(model,samples):
    model.eval()
    total,count,aps=0.,0,[]
    for host,query in pair_batches(samples):
        logits=model(host,query)
        total+=nn.functional.binary_cross_entropy_with_logits(logits,host.y,reduction='sum').item()
        count+=len(host.y)
        for i in range(query.num_graphs):
            mask=host.batch==i
            truth=host.y[mask][logits[mask].argsort(descending=True)]
            precision=truth.cumsum(0)/torch.arange(1,len(truth)+1,dtype=torch.float)
            aps.append(float((precision*truth).sum()/truth.sum().clamp_min(1)))
    return dict(loss=total/count,mean_average_precision=sum(aps)/len(aps),pairs=len(samples))


def train_ranker(epochs=100,seed=73,path=MODEL_PATH,progress=None):
    if not 1<=epochs<=300:
        raise ValueError('Epoch 1–300 arasında olmalı.')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    start=time.perf_counter()
    if progress:progress(dict(epoch=0,epochs=epochs,stage='Etiketli graf çiftleri hazırlanıyor'))
    train=paired_dataset(410,84)
    val=paired_dataset(520,24)
    test=paired_dataset(630,24)
    model=QueryRanker()
    optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    history,best,best_state=[],float('inf'),None
    rng=random.Random(seed)
    for epoch in range(1,epochs+1):
        model.train()
        order=list(train)
        rng.shuffle(order)
        loss_sum,count=0.,0
        for host,query in pair_batches(order):
            optimizer.zero_grad()
            logits=model(host,query)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,host.y)
            loss.backward()
            optimizer.step()
            loss_sum+=loss.item()*len(host.y)
            count+=len(host.y)
        validation=assess(model,val)
        row=dict(epoch=epoch,epochs=epochs,train_loss=loss_sum/count,val_loss=validation['loss'],val_map=validation['mean_average_precision'])
        history.append(row)
        if validation['loss']<best:
            best=validation['loss']
            best_state=copy.deepcopy(model.state_dict())
        if progress:progress(row)
        elif epoch==1 or epoch%20==0:print(row,flush=True)
    model.load_state_dict(best_state)
    model.eval()
    report=dict(format='query-ranker-v1',seed=seed,epochs=epochs,history=history,
                train_pairs=len(train),validation_pairs=len(val),train_seed=410,validation_seed=520,test_seed=630,
                test=assess(model,test),duration_seconds=time.perf_counter()-start,
                best_epoch=min(history,key=lambda r:r['val_loss'])['epoch'],
                scope='Rastgele 3–7 düğümlü hedeflerle, ayrı ana graf/hedef çiftlerinde düğüm üyeliği sıralaması. Başka hedeflerde başarı garantisi yok.')
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.tmp')
    torch.save(dict(format='query-ranker-v1',config=model.config,state=model.state_dict(),report=report),temp)
    temp.replace(path)
    path.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return model,report


def load_ranker(path=MODEL_PATH):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint['format']!='query-ranker-v1':raise ValueError('Arama modeli biçimi geçersiz.')
    model=QueryRanker(**checkpoint['config'])
    model.load_state_dict(checkpoint['state'])
    model.eval()
    return model,checkpoint['report']


if __name__=='__main__':
    _,report=train_ranker()
    print(report['test'])
