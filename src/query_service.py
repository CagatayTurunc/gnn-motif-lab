"""Application adapters and reproducible comparisons for arbitrary queries."""
import itertools
import json
import random
import re
import time
from pathlib import Path
import networkx as nx
from .query_search import search_subgraphs, rooted_neighborhoods


def whole(params,key,default,low,high):
    value=params.get(key,default)
    if isinstance(value,bool) or int(value)!=float(value) or not low<=int(value)<=high:
        raise ValueError(f'{key}: {low}–{high} aralığında tam sayı girin.')
    return int(value)


def parse_graph(nodes='',edges='',max_nodes=1000):
    graph=nx.Graph()
    for node in re.split(r'[,;\s]+',str(nodes).strip()):
        if node:
            if len(node)>80:raise ValueError('Düğüm kimlikleri en fazla 80 karakter olmalı.')
            graph.add_node(node)
    for line in str(edges).splitlines():
        if not line.strip():continue
        pair=re.split(r'[,;\s]+',line.strip())
        if any(len(n)>80 for n in pair):raise ValueError('Düğüm kimlikleri en fazla 80 karakter olmalı.')
        if len(pair)!=2:raise ValueError('Her bağlantı satırında iki düğüm olmalı: A B')
        if pair[0]==pair[1]:raise ValueError('Öz döngü desteklenmiyor.')
        graph.add_edge(*pair)
    if len(graph)>max_nodes or graph.number_of_edges()>10000:
        raise ValueError(f'En fazla {max_nodes} düğüm ve 10.000 kenar desteklenir.')
    return graph


def query_from(params):
    query=parse_graph(params.get('query_nodes',''),params.get('query_edges',''),8)
    if not query:raise ValueError('Hedefe en az bir düğüm ekleyin.')
    return query


def planted_host(query,n=40,seed=777,probability=.035,near=True):
    if not len(query)<=n<=1000:raise ValueError('Ana graf hedefi alacak büyüklükte ve en fazla 1.000 düğümlü olmalı.')
    graph=nx.erdos_renyi_graph(n,probability,seed=seed)
    if graph.number_of_edges()>10000:raise ValueError('Ana graf en fazla 10.000 kenar içerebilir. Olasılığı azaltın.')
    qnodes=list(query)
    starts=[0,n//2] if n>=2*len(query) else [0]
    for j,start in enumerate(starts):
        for a,b in itertools.combinations(range(len(query)),2):
            u,v=start+a,start+b
            if graph.has_edge(u,v):graph.remove_edge(u,v)
            if query.has_edge(qnodes[a],qnodes[b]):graph.add_edge(u,v)
        if near and j==1 and len(query)>1:
            # Exactly one edit under the planted correspondence; may admit a
            # different exact correspondence, so verified search decides.
            u,v=start,start+len(query)-1
            if graph.has_edge(u,v):graph.remove_edge(u,v)
            else:graph.add_edge(u,v)
    if graph.number_of_edges()>10000:raise ValueError('Ana graf 10.000 kenar sınırını aşıyor.')
    return graph


def host_from(params,query=None):
    kind=params.get('host_kind','planted')
    n=whole(params,'host_n',40,1,1000)
    seed=whole(params,'host_seed',777,0,999999)
    p=float(params.get('host_p',.035))
    if not 1<=n<=1000 or not 0<=p<=1:raise ValueError('Düğüm 1–1.000; olasılık 0–1 arasında olmalı.')
    if kind=='custom':return parse_graph(params.get('host_nodes',''),params.get('host_edges',''))
    if kind=='karate':return nx.karate_club_graph()
    if kind=='planted':return planted_host(query,n,seed,p,params.get('near_example',True))
    if kind=='random':
        graph=nx.erdos_renyi_graph(n,p,seed=seed)
        if graph.number_of_edges()>10000:raise ValueError('En fazla 10.000 kenar desteklenir; olasılığı azaltın.')
        return graph
    if kind=='path':return nx.path_graph(n)
    raise ValueError('Bilinmeyen ana graf seçeneği.')


def serialize_graph(graph):
    nodes=list(graph)
    lookup={n:i for i,n in enumerate(nodes)}
    pos=nx.spring_layout(graph,seed=42,iterations=65) if len(graph)<=120 else nx.circular_layout(graph)
    return dict(nodes=[dict(id=lookup[n],label=str(n),degree=graph.degree(n),x=float(pos[n][0]),y=float(pos[n][1])) for n in nodes],
                edges=[[lookup[a],lookup[b]] for a,b in graph.edges()])


def run_search(params,model=None):
    query=query_from(params)
    host=host_from(params,query)
    strategy=params.get('strategy','exact')
    if strategy not in ('exact','guided'):raise ValueError('Arama yöntemi geçersiz.')
    scores,rank_seconds={},0.
    if strategy=='guided':
        if model is None:raise ValueError('Önce örnek alt graf arama modelini eğitin.')
        start=time.perf_counter()
        scores=model.rank(host,query)
        rank_seconds=time.perf_counter()-start
    edits=whole(params,'max_edits',0,0,6)
    pool=whole(params,'pool_size',0,0,1000) if strategy=='guided' else 0
    result=search_subgraphs(host,query,max_edits=edits,scores=scores,pool_size=pool,
                            max_states=whole(params,'max_states',150000,1,2000000),seconds=float(params.get('seconds',8)),
                            max_results=whole(params,'max_results',2000,1,2000))
    hmap={n:i for i,n in enumerate(host)}
    qmap={n:i for i,n in enumerate(query)}
    for match in result['matches']:
        match['nodes']=[hmap[n] for n in match['nodes']]
        match['mapping']=[dict(query=qmap[q],host=hmap[h]) for q,h in match['mapping'].items()]
        for change in match['edge_changes']:
            change['host']=[hmap[n] for n in change['host']]
            change['query']=[qmap[n] for n in change['query']]
    result.update(graph=serialize_graph(host),query=serialize_graph(query),strategy=strategy,
                  ranking_seconds=rank_seconds,total_seconds=result['seconds']+rank_seconds,
                  node_scores=[scores.get(n) for n in host])
    return result


def run_roles(params):
    query=query_from(params)
    host=host_from(params,query)
    center=str(params.get('center',''))
    # Preset numeric graphs use integers; custom graph labels are strings.
    if center not in host:
        matches=[n for n in host if str(n)==center]
        if not matches:raise ValueError('Merkez düğüm ana grafta bulunamadı.')
        center=matches[0]
    result=rooted_neighborhoods(host,center,whole(params,'radius',1,1,2),whole(params,'max_edits',0,0,6))
    hmap={n:i for i,n in enumerate(host)}
    result['query']=serialize_graph(result['query'])
    result['center']=hmap[center]
    for item in result['matches']:
        item['center']=hmap[item['center']]
        item['nodes']=[hmap[n] for n in item['nodes']]
    result['graph']=serialize_graph(host)
    return result


def query_benchmark(model):
    """Separately seeded graph/query pairs; shapes may recur across splits."""
    cases=[('Beşli yol',nx.path_graph(5)),('Beşli çevrim',nx.cycle_graph(5)),
           ('Ev şekli',nx.house_graph()),('Altılı ağaç',nx.from_prufer_sequence([0,1,1,3]))]
    rows=[]
    for i,(name,query) in enumerate(cases):
        host=planted_host(query,n=30,seed=840+i,probability=.04,near=False)
        reference=search_subgraphs(host,query,seconds=8,max_states=2000000)
        start=time.perf_counter()
        scores=model.rank(host,query)
        ranking_seconds=time.perf_counter()-start
        guided=search_subgraphs(host,query,scores=scores,pool_size=18,seconds=8,max_states=2000000)
        truth={frozenset(r['nodes']) for r in reference['matches']}
        found={frozenset(r['nodes']) for r in guided['matches']}
        rows.append(dict(name=name,query_nodes=len(query),host_nodes=len(host),
                         reference_count=len(truth),guided_count=len(found),reference_complete=reference['complete'],
                         recall=len(truth&found)/len(truth) if reference['complete'] and truth else None,
                         exact_states=reference['states'],guided_states=guided['states'],
                         exact_seconds=reference['seconds'],guided_seconds=guided['seconds']+ranking_seconds,
                         ranking_seconds=ranking_seconds,pool_nodes=guided['pool_nodes'],
                         verified_correct=found.issubset(truth) if reference['complete'] else None,
                         possible_node_sets=reference['possible_node_sets']))
    return rows
