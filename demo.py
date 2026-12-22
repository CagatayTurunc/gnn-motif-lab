#!/usr/bin/env python3
"""
GNN Alt Graf İzomorfizması - Ana Demo
Kesin motif araması ve ayrı GNN değerlendirmesi
"""

import networkx as nx
import os
import sys

# src modülünü ekle
sys.path.insert(0, os.path.dirname(__file__))

from src.subgraph_matcher import create_matcher
from src.visualize import (
    visualize_graph,
    visualize_matches,
    visualize_all_types,
    create_summary_visualization
)
from src.utils import print_metrics, calculate_metrics, find_triangles


def demo_basic():
    """Temel demo - Karate Club graf."""
    print("\n" + "="*70)
    print("🥋 DEMO 1: KARATE CLUB GRAF ANALİZİ")
    print("="*70)
    
    # Karate Club grafını yükle
    G = nx.karate_club_graph()
    print(f"\n📊 Graf: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")
    
    # Matcher oluştur
    print("\n🔧 SubgraphMatcher oluşturuluyor...")
    matcher = create_matcher()
    
    # Tüm alt grafları bul
    print("\n🔍 Alt graflar aranıyor...")
    results = matcher.find_all_subgraphs(G)
    
    # Görselleştir
    print("\n🎨 Görselleştirmeler oluşturuluyor...")
    
    # Outputs klasörünü oluştur
    os.makedirs('outputs', exist_ok=True)
    
    # Ana graf
    visualize_graph(
        G,
        title="Karate Club Graf",
        figsize=(12, 8),
        save_path='outputs/karate_club_graph.png'
    )
    
    # 3-parçalı yapılar (Üçgenler) - EN ÖNEMLİ!
    if results['stats']['num_3_part'] > 0:
        visualize_matches(
            G,
            results,
            highlight_type='3-part',
            title="Üçgen Motifleri (3-Parçalı Yapılar)",
            figsize=(16, 12),
            save_path='outputs/triangles_karate.png'
        )
        print(f"   ✅ {results['stats']['num_3_part']} üçgen görselleştirildi")
    
    # Özet görsel
    create_summary_visualization(
        G,
        results,
        save_path='outputs/summary_karate.png'
    )
    
    print("\n✅ Demo 1 tamamlandı!")
    print(f"📁 Görseller 'outputs/' klasöründe")


def demo_custom_graph():
    """Özel graf demo - Daha karmaşık yapı."""
    print("\n" + "="*70)
    print("🌐 DEMO 2: ÖZEL GRAF ANALİZİ (Daha Karmaşık)")
    print("="*70)
    
    # Daha büyük bir graf oluştur
    G = nx.watts_strogatz_graph(n=50, k=4, p=0.3, seed=42)
    print(f"\n📊 Graf: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")
    
    # Matcher
    matcher = create_matcher()
    
    # Alt grafları bul
    print("\n🔍 Alt graflar aranıyor...")
    results = matcher.find_all_subgraphs(G)
    
    # Görselleştir
    print("\n🎨 Görselleştirmeler oluşturuluyor...")
    
    visualize_graph(
        G,
        title="Watts-Strogatz Küçük Dünya Ağı",
        figsize=(14, 10),
        save_path='outputs/custom_graph.png'
    )
    
    # Tüm tipleri görselleştir
    visualize_all_types(G, results, save_dir='outputs')
    
    # Özet
    create_summary_visualization(
        G,
        results,
        save_path='outputs/summary_custom.png'
    )
    
    print("\n✅ Demo 2 tamamlandı!")


def demo_erdos_renyi():
    """Erdős-Rényi rastgele graf demo."""
    print("\n" + "="*70)
    print("🎲 DEMO 3: ERDŐS-RÉNYI RASTGELE GRAF")
    print("="*70)
    
    # Rastgele graf
    G = nx.erdos_renyi_graph(n=40, p=0.15, seed=123)
    print(f"\n📊 Graf: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")
    
    # En büyük bağlı bileşeni al (eğer graf kopuksa)
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
        print(f"   ⚠️  En büyük bağlı bileşen alındı: {G.number_of_nodes()} düğüm")
    
    # Analiz
    matcher = create_matcher()
    results = matcher.find_all_subgraphs(G)
    
    # Görselleştir
    print("\n🎨 Görselleştirmeler oluşturuluyor...")
    
    visualize_matches(
        G,
        results,
        highlight_type='3-part',
        title="Rastgele Graf - Üçgen Motifleri",
        figsize=(14, 10),
        save_path='outputs/triangles_random.png'
    )
    
    create_summary_visualization(
        G,
        results,
        save_path='outputs/summary_random.png'
    )
    
    print("\n✅ Demo 3 tamamlandı!")


def demo_comparison():
    """Farklı grafları karşılaştır."""
    print("\n" + "="*70)
    print("📊 DEMO 4: GRAF KARŞILAŞTIRMASI")
    print("="*70)
    
    graphs = {
        'Karate Club': nx.karate_club_graph(),
        'Dolphins': nx.les_miserables_graph() if hasattr(nx, 'les_miserables_graph') else nx.karate_club_graph(),
        'Barabási-Albert': nx.barabasi_albert_graph(40, 2, seed=42),
        'Watts-Strogatz': nx.watts_strogatz_graph(40, 4, 0.3, seed=42)
    }
    
    matcher = create_matcher()
    
    print("\n📋 Graf Karşılaştırma Tablosu:")
    print("-" * 90)
    print(f"{'Graf':<20} {'Düğüm':<10} {'Kenar':<10} {'1-Parça':<12} {'2-Parça':<12} {'3-Parça':<12}")
    print("-" * 90)
    
    for name, G in graphs.items():
        results = matcher.find_all_subgraphs(G, find_1_part=False, find_2_part=False, find_3_part=True)
        
        print(f"{name:<20} {G.number_of_nodes():<10} {G.number_of_edges():<10} "
              f"{results['stats']['num_1_part']:<12} "
              f"{results['stats']['num_2_part']:<12} "
              f"{results['stats']['num_3_part']:<12}")
    
    print("-" * 90)
    print("\n✅ Demo 4 tamamlandı!")


def demo_performance_metrics():
    """Performans metrikleri demo."""
    print("\n" + "="*70)
    print("📈 DEMO 5: PERFORMANS METRİKLERİ")
    print("="*70)
    
    from src.train import load_trained_model
    from src.inference import benchmark
    import json
    model, report = load_trained_model()
    rows = benchmark(model)
    for row in rows:
        print(f"{row['name']}: {row['motif']} | referans={row['exact_count']} tahmin={row['predicted_count']} F1={row['f1']:.3f} FP={row['false_positives']} FN={row['false_negatives']}")
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/benchmark.json', 'w') as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)


def demo_all():
    """Tüm demoları çalıştır."""
    print("\n" + "🌟"*35)
    print("GNN İLE ALT GRAF İZOMORFİZMASI - TAM DEMO")
    print("Geniş Durum Uzaylarında Sezgisel ve Makine Öğrenmesi Odaklı Çözüm")
    print("🌟"*35)
    
    try:
        demo_basic()
        demo_custom_graph()
        demo_erdos_renyi()
        demo_comparison()
        demo_performance_metrics()
        
        print("\n" + "="*70)
        print("🎉 TÜM DEMOLAR BAŞARIYLA TAMAMLANDI!")
        print("="*70)
        print("\n📁 Tüm görseller 'outputs/' klasöründe")
        print("📊 Proje başarıyla çalıştı - Kesin arama demoları tamamlandı. GNN başarısı ayrı metriklerle ölçüldü. 🎯")
        print("\n💡 İpucu: Görselleri açıp sonuçları inceleyin!")
        
    except Exception as e:
        print(f"\n❌ Hata oluştu: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Ana fonksiyon."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='GNN Alt Graf İzomorfizması Demo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python demo.py --all              # Tüm demoları çalıştır
  python demo.py --basic            # Temel demo (Karate Club)
  python demo.py --custom           # Özel graf demo
  python demo.py --random           # Rastgele graf demo
  python demo.py --compare          # Graf karşılaştırma
  python demo.py --metrics          # Performans metrikleri
        """
    )
    
    parser.add_argument('--search', action='store_true', help='Serbest hedef / GNN aday daraltma deneyi')
    parser.add_argument('--all', action='store_true', help='Tüm demoları çalıştır')
    parser.add_argument('--basic', action='store_true', help='Temel demo')
    parser.add_argument('--custom', action='store_true', help='Özel graf demo')
    parser.add_argument('--random', action='store_true', help='Rastgele graf demo')
    parser.add_argument('--compare', action='store_true', help='Graf karşılaştırma')
    parser.add_argument('--metrics', action='store_true', help='Performans metrikleri')
    
    args = parser.parse_args()
    
    # Hiçbir argüman verilmemişse tümünü çalıştır
    if not any(vars(args).values()):
        args.all = True
    
    if args.search:
        from src.query_model import load_ranker
        from src.query_service import query_benchmark
        import json
        model, _ = load_ranker()
        rows = query_benchmark(model)
        os.makedirs('outputs',exist_ok=True)
        with open('outputs/query_benchmark.json','w') as file:
            json.dump(rows,file,ensure_ascii=False,indent=2)
        for row in rows:
            print(f"{row['name']}: sonuç {row['reference_count']} / {row['guided_count']}; durum {row['exact_states']} / {row['guided_states']}; recall={row['recall']}")
    elif args.all:
        demo_all()
    else:
        if args.basic:
            demo_basic()
        if args.custom:
            demo_custom_graph()
        if args.random:
            demo_erdos_renyi()
        if args.compare:
            demo_comparison()
        if args.metrics:
            demo_performance_metrics()


if __name__ == "__main__":
    main()
