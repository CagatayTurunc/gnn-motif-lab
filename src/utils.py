"""
Yardımcı Fonksiyonlar
Graf işleme, veri hazırlama ve genel yardımcı işlevler
"""

import torch
import networkx as nx
import numpy as np
from typing import List, Tuple, Dict, Set
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx


def networkx_to_pyg(G: nx.Graph) -> Data:
    """
    NetworkX grafını PyTorch Geometric formatına çevirir.
    
    Args:
        G: NetworkX graf objesi
        
    Returns:
        PyTorch Geometric Data objesi
    """
    # Fresh features prevent parent graph degrees leaking between candidates.
    nodes = list(G.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    edges = [(index[u], index[v]) for u, v in G.edges()]
    if not G.is_directed():
        edges += [(v, u) for u, v in edges.copy() if u != v]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    features = torch.tensor([[float(G.degree(n))] for n in nodes], dtype=torch.float).reshape(-1, 1)
    return Data(x=features, edge_index=edge_index, num_nodes=len(nodes))


def pyg_to_networkx(data: Data) -> nx.Graph:
    """
    PyTorch Geometric formatını NetworkX'e çevirir.
    
    Args:
        data: PyTorch Geometric Data objesi
        
    Returns:
        NetworkX graf objesi
    """
    G = nx.Graph()
    
    # Düğümleri ekle
    num_nodes = data.x.shape[0] if data.x is not None else data.edge_index.max().item() + 1
    G.add_nodes_from(range(num_nodes))
    
    # Kenarları ekle
    if data.edge_index is not None:
        edges = data.edge_index.t().numpy()
        G.add_edges_from(edges)
    
    return G


def find_triangles(G: nx.Graph) -> List[Set[int]]:
    """
    Graf içindeki tüm üçgenleri (3-parçalı yapıları) bulur.
    
    Args:
        G: NetworkX graf objesi
        
    Returns:
        Üçgen düğüm setlerinin listesi
    """
    from .motifs import exact_matches
    return exact_matches(G, 'triangle')


def find_edges(G: nx.Graph) -> List[Tuple[int, int]]:
    """
    Graf içindeki tüm kenarları (2-parçalı yapıları) bulur.
    
    Args:
        G: NetworkX graf objesi
        
    Returns:
        Kenar tuple'larının listesi
    """
    return list(G.edges())


def find_single_nodes(G: nx.Graph) -> List[int]:
    """
    Graf içindeki tüm düğümleri (1-parçalı yapıları) bulur.
    
    Args:
        G: NetworkX graf objesi
        
    Returns:
        Düğüm ID'lerinin listesi
    """
    return list(G.nodes())


def calculate_node_features(G: nx.Graph) -> Dict[int, np.ndarray]:
    """
    Her düğüm için özellik vektörü hesaplar.
    
    Args:
        G: NetworkX graf objesi
        
    Returns:
        Düğüm ID -> özellik vektörü dictionary'si
    """
    features = {}
    
    for node in G.nodes():
        # Temel özellikler
        degree = G.degree(node)
        clustering = nx.clustering(G, node)
        
        # Komşuluk özellikleri
        neighbors = list(G.neighbors(node))
        avg_neighbor_degree = np.mean([G.degree(n) for n in neighbors]) if neighbors else 0
        
        # Özellik vektörünü oluştur
        features[node] = np.array([
            degree,
            clustering,
            avg_neighbor_degree,
            len(neighbors)
        ])
    
    return features


def subgraph_isomorphism(G: nx.Graph, H: nx.Graph) -> List[Dict[int, int]]:
    """
    H alt grafının G içindeki tüm izomorfik eşleşmelerini bulur.
    
    Args:
        G: Ana graf
        H: Aranacak alt graf
        
    Returns:
        Eşleşme dictionary'lerinin listesi (H düğümü -> G düğümü)
    """
    from networkx.algorithms import isomorphism
    
    GM = isomorphism.GraphMatcher(G, H)
    matches = []
    
    for mapping in GM.subgraph_isomorphisms_iter():
        # Mapping'i ters çevir (G -> H yerine H -> G)
        reverse_mapping = {v: k for k, v in mapping.items()}
        matches.append(reverse_mapping)
    
    return matches


def generate_random_graph(n_nodes: int, edge_prob: float = 0.3, seed: int = None) -> nx.Graph:
    """
    Rastgele bir graf oluşturur.
    
    Args:
        n_nodes: Düğüm sayısı
        edge_prob: Kenar oluşturma olasılığı
        seed: Random seed
        
    Returns:
        NetworkX graf objesi
    """
    if seed is not None:
        np.random.seed(seed)
    
    G = nx.erdos_renyi_graph(n_nodes, edge_prob, seed=seed)
    return G


def calculate_metrics(true_matches: List[Set], predicted_matches: List[Set]) -> Dict[str, float]:
    """
    Alt graf eşleştirme performans metriklerini hesaplar.
    
    Args:
        true_matches: Gerçek eşleşmeler
        predicted_matches: Tahmin edilen eşleşmeler
        
    Returns:
        Metrik dictionary'si (accuracy, precision, recall, f1)
    """
    # Setleri frozenset'e çevir (hashable olması için)
    true_set = {frozenset(m) for m in true_matches}
    pred_set = {frozenset(m) for m in predicted_matches}
    
    # True Positive, False Positive, False Negative
    tp = len(true_set & pred_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    
    # Metrikler
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = None  # No candidate negatives supplied; accuracy is undefined.
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn
    }


def print_metrics(metrics: Dict[str, float]):
    """
    Metrikleri güzel bir formatta yazdırır.
    
    Args:
        metrics: Metrik dictionary'si
    """
    print("\n" + "="*50)
    print("📊 PERFORMANS METRİKLERİ")
    print("="*50)
    if metrics.get("accuracy") is not None:
        print(f"Doğruluk (Accuracy):  {metrics['accuracy']:.2%}")
    print(f"Kesinlik (Precision): {metrics['precision']:.2%}")
    print(f"Duyarlılık (Recall):  {metrics['recall']:.2%}")
    print(f"F1 Skoru:             {metrics['f1']:.2%}")
    print("-"*50)
    print(f"Doğru Pozitif:  {metrics['true_positives']}")
    print(f"Yanlış Pozitif: {metrics['false_positives']}")
    print(f"Yanlış Negatif: {metrics['false_negatives']}")
    print("="*50 + "\n")


def save_results(results: Dict, filename: str):
    """
    Sonuçları dosyaya kaydeder.
    
    Args:
        results: Sonuç dictionary'si
        filename: Kayıt dosyası adı
    """
    import json
    
    # Setleri listeye çevir (JSON serialization için)
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, (set, frozenset)):
            serializable_results[key] = list(value)
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], (set, frozenset)):
            serializable_results[key] = [list(v) for v in value]
        else:
            serializable_results[key] = value
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Sonuçlar kaydedildi: {filename}")
