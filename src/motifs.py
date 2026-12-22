"""Exact reference algorithms, independent of learned inference."""
import itertools
import math
import networkx as nx

MOTIFS = {
    'node': ('Tek düğüm', nx.empty_graph(1)),
    'edge': ('Kenar', nx.path_graph(2)),
    'triangle': ('Üçgen', nx.complete_graph(3)),
    'square': ('Kare', nx.cycle_graph(4)),
    'star': ('Yıldız', nx.star_graph(3)),
    'clique_4': ('Tam bağlı dörtlü', nx.complete_graph(4)),
}
CLASSES = ['other'] + list(MOTIFS)


def validate_graph(graph):
    if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError('Yönsüz, basit ve öz döngüsüz bir graf kullanın.')


def exact_matches(graph, motif):
    """Induced matches: each node set is returned exactly once."""
    validate_graph(graph)
    query = MOTIFS[motif][1]
    size = len(query)
    if motif == 'triangle':
        result = []
        for clique in nx.enumerate_all_cliques(graph):
            if len(clique) > 3:
                break
            if len(clique) == 3:
                result.append(set(clique))
        return result
    return [set(nodes) for nodes in itertools.combinations(graph.nodes(), size)
            if nx.is_isomorphic(graph.subgraph(nodes), query)]


def topology_label(graph):
    for name, (_, template) in MOTIFS.items():
        if len(graph) == len(template) and nx.is_isomorphic(graph, template):
            return CLASSES.index(name)
    return 0


def candidates(graph, size, limit=60000):
    validate_graph(graph)
    count = math.comb(len(graph), size) if len(graph) >= size else 0
    if count > limit:
        raise ValueError(f'{count:,} aday sınırı aşıyor ({limit:,}). Düğüm sayısını azaltın; sonuçlar sessizce kesilmez.')
    return list(itertools.combinations(graph.nodes(), size))


def match_metrics(truth, predicted, total_candidates=None):
    actual = {frozenset(x) for x in truth}
    found = {frozenset(x) for x in predicted}
    tp, fp, fn = len(actual & found), len(found - actual), len(actual - found)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not actual else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    result = dict(precision=precision, recall=recall,
                  f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                  true_positives=tp, false_positives=fp, false_negatives=fn)
    if total_candidates is not None:
        tn = total_candidates - tp - fp - fn
        result.update(true_negatives=tn, accuracy=(tp + tn) / total_candidates if total_candidates else None)
    return result
