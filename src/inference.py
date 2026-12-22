"""Batched learned predictions. No exact topology filtering in this path."""
import itertools
import math
import time
import torch
from torch_geometric.data import Batch
from .model import motif_data
from .motifs import CLASSES, MOTIFS, candidates, exact_matches, match_metrics


@torch.no_grad()
def predict_motifs(model, graph, motif='triangle', threshold=0.5, batch_size=256):
    model.eval()
    combinations = candidates(graph, len(MOTIFS[motif][1]))
    class_id = CLASSES.index(motif)
    scores = []
    matches = []
    start = time.perf_counter()
    for offset in range(0, len(combinations), batch_size):
        group = combinations[offset:offset + batch_size]
        batch = Batch.from_data_list([motif_data(graph.subgraph(nodes)) for nodes in group])
        probabilities = model(batch.x, batch.edge_index, batch.batch).softmax(-1)
        for nodes, probability in zip(group, probabilities[:, class_id].tolist()):
            if probability >= threshold:
                matches.append(set(nodes))
                scores.append(probability)
    return dict(matches=matches, scores=scores, candidates=len(combinations),
                seconds=time.perf_counter() - start)


def compare(model, graph, motif='triangle', threshold=0.5):
    # Same candidate domain for model and independent reference.
    combinations = candidates(graph, len(MOTIFS[motif][1]))
    start = time.perf_counter()
    truth = exact_matches(graph, motif)
    exact_seconds = time.perf_counter() - start
    prediction = predict_motifs(model, graph, motif, threshold)
    return dict(truth=truth, **prediction, exact_seconds=exact_seconds,
                metrics=match_metrics(truth, prediction['matches'], len(combinations)))


def benchmark(model):
    """Unseen hosts; no retraining or checkpoint selection on these results."""
    import networkx as nx
    cases = [('Karate Club', nx.karate_club_graph(), 'triangle'),
             ('Rastgele · 901', nx.erdos_renyi_graph(18, .25, seed=901), 'triangle'),
             ('Küçük dünya · 902', nx.watts_strogatz_graph(18, 4, .25, seed=902), 'triangle'),
             ('Rastgele · 903', nx.erdos_renyi_graph(12, .3, seed=903), 'square'),
             ('Rastgele · 904', nx.erdos_renyi_graph(12, .2, seed=904), 'star'),
             ('Tam graf K6', nx.complete_graph(6), 'clique_4'),
             ('Üçgensiz yol', nx.path_graph(12), 'triangle')]
    rows = []
    for name, graph, motif in cases:
        result = compare(model, graph, motif)
        rows.append(dict(name=name, motif=motif, nodes=len(graph), edges=graph.number_of_edges(),
                         exact_count=len(result['truth']), predicted_count=len(result['matches']),
                         candidates=result['candidates'], seconds=result['seconds'],
                         exact_seconds=result['exact_seconds'], **result['metrics']))
    return rows
