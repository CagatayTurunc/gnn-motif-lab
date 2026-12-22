"""
Alt Graf Eşleştirme Algoritması
GNN tabanlı alt graf izomorfizması - 1, 2, 3 parçalı yapıları bulma
"""

import torch
import networkx as nx
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
import itertools

from .model import SubgraphGNN
from .utils import (
    networkx_to_pyg,
    find_triangles,
    find_edges,
    find_single_nodes,
    subgraph_isomorphism
)


class SubgraphMatcher:
    """
    Kesin motif araması ve ayrıca eğitilmiş GNN ile benzerlik araması.
    
    Ana graf içerisinde 1-parçalı (düğüm), 2-parçalı (kenar) ve 
    3-parçalı (üçgen) yapıları tespit eder.
    """
    
    def __init__(
        self,
        model: Optional[SubgraphGNN] = None,
        similarity_threshold: float = 0.85,
        device: str = 'cpu'
    ):
        """
        Args:
            model: Eğitilmiş GNN modeli (None ise yeni model oluşturur)
            similarity_threshold: Benzerlik eşiği (0-1 arası)
            device: Hesaplama cihazı ('cpu' veya 'cuda')
        """
        self.device = device
        self.similarity_threshold = similarity_threshold
        
        # Model yükle veya oluştur
        if model is None:
            from .query_model import MODEL_PATH, load_ranker
            if MODEL_PATH.exists():
                self.model, self.training_report = load_ranker()
            else:
                from .model import create_model
                self.model = create_model()

        else:
            self.model = model
        
        self.model.to(device)
        self.model.eval()
        
        # Sonuçları sakla
        self.last_results = {}
    
    def find_all_subgraphs(
        self,
        G: nx.Graph,
        find_1_part: bool = True,
        find_2_part: bool = True,
        find_3_part: bool = True
    ) -> Dict[str, List]:
        """
        Grafdaki tüm alt graf motiflerini bulur.
        
        Args:
            G: Ana NetworkX graf
            find_1_part: 1-parçalı yapıları bul (tekil düğümler)
            find_2_part: 2-parçalı yapıları bul (kenarlar)
            find_3_part: 3-parçalı yapıları bul (üçgenler)
            
        Returns:
            Bulunan alt grafları içeren dictionary
        """
        results = {
            '1-part': [],  # Tekil düğümler
            '2-part': [],  # Kenarlar
            '3-part': [],  # Üçgenler
            'stats': {}
        }
        
        print("🔍 Alt graf arama başlatılıyor...")
        print(f"📊 Graf bilgisi: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")
        
        # 1-Parçalı yapılar (Tekil düğümler)
        if find_1_part:
            print("\n🔹 1-parçalı yapılar aranıyor (tekil düğümler)...")
            single_nodes = find_single_nodes(G)
            results['1-part'] = single_nodes
            print(f"   ✅ {len(single_nodes)} düğüm bulundu")
        
        # 2-Parçalı yapılar (Kenarlar)
        if find_2_part:
            print("\n🔹 2-parçalı yapılar aranıyor (kenarlar)...")
            edges = find_edges(G)
            results['2-part'] = edges
            print(f"   ✅ {len(edges)} kenar bulundu")
        
        # 3-Parçalı yapılar (Üçgenler) - En kritik kısım!
        if find_3_part:
            print("\n🔹 3-parçalı yapılar aranıyor (üçgenler)...")
            triangles = find_triangles(G)
            results['3-part'] = triangles
            print(f"   ✅ {len(triangles)} üçgen bulundu")
        
        # İstatistikler
        results['stats'] = {
            'total_nodes': G.number_of_nodes(),
            'total_edges': G.number_of_edges(),
            'num_1_part': len(results['1-part']),
            'num_2_part': len(results['2-part']),
            'num_3_part': len(results['3-part']),
            'clustering_coefficient': nx.average_clustering(G) if G.number_of_nodes() > 0 else 0,
            'density': nx.density(G)
        }
        
        self.last_results = results
        
        print("\n" + "="*50)
        print("✅ ALT GRAF ARAMA TAMAMLANDI")
        print("="*50)
        self._print_summary(results)
        
        return results
    
    def find_similar_subgraphs(
        self,
        G: nx.Graph,
        query_subgraph: nx.Graph,
        top_k: int = 10,
        use_gnn: bool = True,
        max_edits: int = 0,
        pool_size: int = 0,
        max_states: int = 150000,
        seconds: float = 8
    ) -> List[Tuple[Set[int], float]]:
        """
        Serbest 1–8 düğümlü hedef için bütçeli arama yapar.
        Kapsam ve durma nedeni last_query_search alanında raporlanır.
        Eski motif checkpoint'i kullanılırsa yalnız sabit sınıflar desteklenir.
        
        Args:
            G: Ana graf
            query_subgraph: Aranacak alt graf
            top_k: En benzer k sonuç
            use_gnn: GNN embedding kullan (False ise klasik izomorfizm)
            
        Returns:
            (düğüm_seti, benzerlik_skoru) tuple'larının listesi
        """
        from .query_model import QueryRanker
        from .query_search import search_subgraphs
        if not use_gnn or isinstance(self.model, QueryRanker):
            scores = self.model.rank(G, query_subgraph) if use_gnn else None
            self.last_query_search = search_subgraphs(G, query_subgraph, max_edits=max_edits,
                scores=scores, pool_size=pool_size if use_gnn else 0,
                max_states=max_states, seconds=seconds)
            return [(set(row['nodes']), row['similarity'])
                    for row in self.last_query_search['matches'][:top_k]]
        if max_edits:
            raise ValueError('Kenar toleransı için models/query_ranker.pt arama modelini yükleyin.')

        from .model import MotifGNN
        from .motifs import MOTIFS
        from .inference import predict_motifs
        if not isinstance(self.model, MotifGNN):
            raise ValueError('GNN araması için models/motif_gnn.pt modelini yükleyin; rastgele embedding benzerliği kullanılmaz.')
        motif = next((name for name, (_, template) in MOTIFS.items()
                      if nx.is_isomorphic(query_subgraph, template)), None)
        if motif is None:
            raise ValueError('Öğrenilmiş arama yalnızca tanımlı 1–4 düğümlü motifleri destekler.')
        prediction = predict_motifs(self.model, G, motif, self.similarity_threshold)
        ranked = list(zip(prediction['matches'], prediction['scores']))
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]

    def find_motifs(
        self,
        G: nx.Graph,
        motif_type: str = 'triangle'
    ) -> List[Set[int]]:
        """
        Belirli bir motif türündeki tüm örnekleri bulur.
        
        Args:
            G: Ana graf
            motif_type: Motif türü ('triangle', 'square', 'star', 'clique_4')
            
        Returns:
            Motif düğüm setlerinin listesi
        """
        from .motifs import exact_matches
        return exact_matches(G, motif_type)

    def _generate_candidate_subgraphs(
        self,
        G: nx.Graph,
        size: int,
        max_candidates: int = 1000
    ) -> List[List[int]]:
        """
        Belirli boyutta aday alt graflar oluşturur.
        
        Args:
            G: Ana graf
            size: Alt graf boyutu (düğüm sayısı)
            max_candidates: Maksimum aday sayısı
            
        Returns:
            Aday düğüm listelerinin listesi
        """
        from .motifs import candidates
        return [list(nodes) for nodes in candidates(G, size, max_candidates)]

    def _bfs_subgraph(
        self,
        G: nx.Graph,
        start_node: int,
        size: int
    ) -> List[int]:
        """
        BFS ile başlangıç düğümünden size kadar düğüm toplar.
        
        Args:
            G: Graf
            start_node: Başlangıç düğümü
            size: Hedef boyut
            
        Returns:
            Düğüm listesi
        """
        visited = [start_node]
        queue = [start_node]
        
        while queue and len(visited) < size:
            node = queue.pop(0)
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    visited.append(neighbor)
                    queue.append(neighbor)
                    if len(visited) >= size:
                        break
        
        return visited[:size]
    
    def _find_squares(self, G: nx.Graph) -> List[Set[int]]:
        """4-cycle (kare) yapıları bulur."""
        squares = []
        checked = set()
        
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            for i, n1 in enumerate(neighbors):
                for n2 in neighbors[i+1:]:
                    # n1 ve n2'nin ortak komşusu var mı?
                    common = set(G.neighbors(n1)) & set(G.neighbors(n2))
                    common.discard(node)
                    for c in common:
                        square = frozenset([node, n1, n2, c])
                        if square not in checked and len(square) == 4:
                            # Kare olduğunu doğrula (cycle)
                            subG = G.subgraph(square)
                            if subG.number_of_edges() == 4:
                                squares.append(set(square))
                                checked.add(square)
        
        return squares
    
    def _find_stars(self, G: nx.Graph, min_leaves: int = 3) -> List[Set[int]]:
        """Yıldız yapıları bulur (1 merkez + çoklu uç)."""
        stars = []
        
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if len(neighbors) >= min_leaves:
                # Bu düğüm bir yıldız merkezi olabilir
                # Uç düğümler birbirine bağlı olmamalı
                is_star = True
                for i, n1 in enumerate(neighbors):
                    for n2 in neighbors[i+1:]:
                        if G.has_edge(n1, n2):
                            is_star = False
                            break
                    if not is_star:
                        break
                
                if is_star:
                    star = {node} | set(neighbors)
                    stars.append(star)
        
        return stars
    
    def _find_cliques(self, G: nx.Graph, size: int) -> List[Set[int]]:
        """Belirli boyutta clique'ler bulur."""
        return [set(c) for c in nx.enumerate_all_cliques(G) if len(c) == size]

    def _print_summary(self, results: Dict):
        """Sonuçların özetini yazdırır."""
        print(f"\n📊 Özet İstatistikler:")
        print(f"   • Toplam Düğüm: {results['stats']['total_nodes']}")
        print(f"   • Toplam Kenar: {results['stats']['total_edges']}")
        print(f"   • 1-Parçalı (Düğümler): {results['stats']['num_1_part']}")
        print(f"   • 2-Parçalı (Kenarlar): {results['stats']['num_2_part']}")
        print(f"   • 3-Parçalı (Üçgenler): {results['stats']['num_3_part']}")
        print(f"   • Clustering Katsayısı: {results['stats']['clustering_coefficient']:.4f}")
        print(f"   • Graf Yoğunluğu: {results['stats']['density']:.4f}")
    
    def get_last_results(self) -> Dict:
        """Son aramanın sonuçlarını döndürür."""
        return self.last_results
    
    def save_model(self, path: str):
        """Modeli kaydeder."""
        from .model import MotifGNN
        from .query_model import QueryRanker
        if isinstance(self.model,QueryRanker) and hasattr(self,'training_report'):
            torch.save(dict(format='query-ranker-v1',config=self.model.config,state=self.model.state_dict(),report=self.training_report),path)
            return
        if not isinstance(self.model, MotifGNN) or not hasattr(self, 'training_report'):
            raise ValueError('Kaydetmek için önce eğitilmiş bir motif modeli yükleyin.')
        torch.save(dict(format='motif-gin-v1', config=self.model.config,
                        model_state_dict=self.model.state_dict(), report=self.training_report), path)

    def load_model(self, path: str):
        """Model yükler."""
        from .train import load_trained_model
        from .query_model import load_ranker
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('format') == 'query-ranker-v1':
            self.model, self.training_report = load_ranker(path)
        else:
            self.model, self.training_report = load_trained_model(path)
        self.similarity_threshold = 0.5
        self.model.eval()


def create_matcher(
    model_path: Optional[str] = None,
    device: str = 'cpu'
) -> SubgraphMatcher:
    """
    SubgraphMatcher oluşturma yardımcı fonksiyonu.
    
    Args:
        model_path: Eğitilmiş model dosyası (None ise yeni model)
        device: Hesaplama cihazı
        
    Returns:
        SubgraphMatcher örneği
    """
    matcher = SubgraphMatcher(device=device)
    
    if model_path is not None:
        matcher.load_model(model_path)
    
    return matcher


if __name__ == "__main__":
    # Test
    print("🧪 SubgraphMatcher testi...")
    
    # Test grafı oluştur
    G = nx.karate_club_graph()
    print(f"\n📊 Test grafı: Karate Club ({G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar)")
    
    # Matcher oluştur
    matcher = create_matcher()
    
    # Tüm alt grafları bul
    results = matcher.find_all_subgraphs(G)
    
    print("\n✅ Test başarılı!")
    print(f"   • {results['stats']['num_3_part']} üçgen bulundu")
