"""Bounded induced matching with explicit edge-edit semantics and completeness.

Neural scores only order/restrict candidate domains. Every returned mapping is
verified against adjacency; learned filtering is never claimed to be complete.
"""
import itertools
import math
import time
import networkx as nx
from .motifs import validate_graph


def search_subgraphs(host, query, max_edits=0, scores=None, pool_size=0,
                     max_states=150000, seconds=8, max_results=2000, fixed=None):
    validate_graph(host)
    validate_graph(query)
    if not 1 <= len(query) <= 8:
        raise ValueError('Hedef alt graf 1–8 düğüm içermeli; boş hedef desteklenmiyor.')
    if not 0 <= max_edits <= min(6, len(query) * (len(query)-1)//2):
        raise ValueError('Kenar toleransı 0–6 arasında ve olası kenar sayısından küçük/eşit olmalı.')
    if not 1 <= max_states <= 2000000 or not .05 <= seconds <= 30:
        raise ValueError('Geçersiz arama bütçesi.')
    if not 1 <= max_results <= 5000 or pool_size < 0:
        raise ValueError('Geçersiz sonuç veya aday havuzu sınırı.')
    start = time.perf_counter()
    hnodes, qnodes = list(host), list(query)
    hindex = {n:i for i,n in enumerate(hnodes)}
    hadj, qadj = {n:set(host[n]) for n in host}, {n:set(query[n]) for n in query}
    scores = scores or {}
    ordered = sorted(hnodes, key=lambda n:(-float(scores.get(n,0)),hindex[n]))
    pool = ordered[:pool_size] if pool_size else ordered
    pool_set = set(pool)
    removed = len(host)-len(pool)
    domains = {q:[h for h in pool if host.degree(h) >= max(0,query.degree(q)-max_edits)] for q in query}
    fixed = fixed or {}
    if any(q not in query or h not in host for q,h in fixed.items()) or len(set(fixed.values())) != len(fixed):
        raise ValueError('Geçersiz sabit düğüm eşleştirmesi.')
    for q,h in fixed.items():
        domains[q] = [h] if h in pool_set and h in domains[q] else []
    # Swapping true/false twins is an automorphism. Canonical order removes
    # duplicate permutations without discarding any distinct host node set.
    twins = {q:[r for r in qnodes[:i] if qadj[q]-{r} == qadj[r]-{q} and q not in fixed and r not in fixed]
             for i,q in enumerate(qnodes)}
    mapping, used, found = {}, set(), {}
    states, pruned, leaves = 0, 0, 0
    stopped, first_result = None, None

    def walk(cost):
        nonlocal states, pruned, leaves, stopped, first_result
        if stopped:
            return
        if time.perf_counter()-start >= seconds:
            stopped = 'time_limit'
            return
        if states >= max_states:
            stopped = 'state_limit'
            return
        if len(mapping) == len(query):
            leaves += 1
            key = frozenset(used)
            if key not in found or cost < found[key]['edits']:
                if first_result is None:
                    first_result = time.perf_counter()-start
                found[key] = dict(nodes=list(used), mapping=dict(mapping), edits=cost)
            if len(found) >= max_results:
                stopped = 'result_limit'
            return
        remaining = [q for q in qnodes if q not in mapping]
        # Fixed anchors first, then most constrained query vertex.
        q = min(remaining,key=lambda v:(v not in fixed,-sum(r in mapping for r in qadj[v]),len(domains[v]),-query.degree(v),qnodes.index(v)))
        for h in domains[q]:
            if stopped:
                return
            if states >= max_states:
                stopped = 'state_limit'
                return
            if h in used:
                continue
            states += 1
            if states % 128 == 0 and time.perf_counter()-start >= seconds:
                stopped = 'time_limit'
                return
            if any(r in mapping and hindex[h] < hindex[mapping[r]] for r in twins[q]):
                pruned += 1
                continue
            delta = sum((r in qadj[q]) != (mapped in hadj[h]) for r,mapped in mapping.items())
            if cost+delta > max_edits:
                pruned += 1
                continue
            mapping[q] = h
            used.add(h)
            walk(cost+delta)
            used.remove(h)
            del mapping[q]
    walk(0)
    exhausted = stopped is None
    complete = exhausted and removed == 0
    denominator = len(query)*(len(query)-1)//2
    results = sorted(found.values(),key=lambda r:(r['edits'],sorted(hindex[n] for n in r['nodes'])))
    for result in results:
        result['nodes'] = sorted(result['nodes'],key=hindex.get)
        result['similarity'] = 1-result['edits']/denominator if denominator else 1.0
        result['distance_certified'] = exhausted or result['edits']==0
        edits = []
        for a,b in itertools.combinations(qnodes,2):
            u,v = result['mapping'][a],result['mapping'][b]
            if query.has_edge(a,b) != host.has_edge(u,v):
                edits.append(dict(query=[a,b],host=[u,v],operation='ekle' if query.has_edge(a,b) else 'sil'))
        result['edge_changes'] = edits
    return dict(matches=results, complete=complete, search_exhausted=exhausted,
                stop_reason=stopped or ('candidate_pool' if removed else 'exhausted'),
                states=states, pruned=pruned, verified_mappings=leaves,
                pool_nodes=len(pool), omitted_nodes=removed,
                possible_node_sets=math.comb(len(host),len(query)) if len(host)>=len(query) else 0,
                first_result_seconds=first_result, seconds=time.perf_counter()-start,
                max_edits=max_edits, max_states=max_states,
                definition='Aynı sayıda düğümün en iyi bire bir eşleştirmesinde eksik + fazla kenar sayısı. Düğüm ekleme/silme yok.')


def rooted_neighborhoods(host, center, radius=1, max_edits=0, seconds=8):
    """Group vertices by rooted induced ego topology, not interests/identity."""
    validate_graph(host)
    if center not in host or radius not in (1,2):
        raise ValueError('Geçerli bir merkez ve 1 veya 2 adım seçin.')
    query = nx.ego_graph(host,center,radius=radius)
    if len(query)>8:
        raise ValueError('Seçili kişinin çevresi 8 düğümden büyük. Başka kişi veya daha küçük yarıçap seçin.')
    start = time.perf_counter()
    matches, skipped, checked, complete = [], 0, 0, True
    for node in host:
        remaining = seconds-(time.perf_counter()-start)
        if remaining<.05:
            complete=False
            break
        ego = nx.ego_graph(host,node,radius=radius)
        if len(ego)!=len(query):
            skipped+=1
            continue
        result = search_subgraphs(ego,query,max_edits=max_edits,fixed={center:node},
                                 seconds=remaining,max_states=100000,max_results=5000)
        checked+=1
        if not result['complete']:
            complete=False
        if result['matches']:
            best=result['matches'][0]
            matches.append(dict(center=node,nodes=list(ego),edits=best['edits'],
                                similarity=best['similarity'],distance_certified=best['distance_certified']))
    return dict(center=center,radius=radius,query=query,matches=matches,checked=checked,
                different_size=skipped,complete=complete,seconds=time.perf_counter()-start,
                definition='Merkez düğüm sabit tutularak indüklenmiş ego grafları karşılaştırılır. Farklı büyüklükteki çevreler bu ölçütte eşleşmez.')
