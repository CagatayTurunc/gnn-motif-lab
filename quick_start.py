#!/usr/bin/env python3
"""
Hızlı Başlangıç Script'i
En basit kullanım - tek komutla çalıştır!
"""

import networkx as nx
import sys
import os

# src modülünü ekle
sys.path.insert(0, os.path.dirname(__file__))

from src.subgraph_matcher import create_matcher
from src.visualize import visualize_matches, create_summary_visualization


def quick_demo():
    """
    En basit demo - hızlı test için.
    Kesin arama ve görselleştirme için hızlı başlangıç.
    """
    
    print("\n" + "🚀"*30)
    print("GNN ALT GRAF İZOMORFİZMASI - HIZLI BAŞLANGIÇ")
    print("🚀"*30 + "\n")
    
    # 1. Graf oluştur
    print("📊 1. Graf oluşturuluyor...")
    G = nx.karate_club_graph()
    print(f"   ✅ {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar\n")
    
    # 2. Matcher oluştur
    print("🔧 2. Alt graf eşleştirici hazırlanıyor...")
    matcher = create_matcher()
    print("   ✅ Matcher hazır\n")
    
    # 3. Alt grafları bul
    print("🔍 3. Alt graflar aranıyor...")
    results = matcher.find_all_subgraphs(G)
    
    # 4. Sonuçları göster
    print("\n" + "="*60)
    print("📋 SONUÇLAR:")
    print("="*60)
    print(f"✨ 1-Parçalı Yapılar (Düğümler): {results['stats']['num_1_part']}")
    print(f"✨ 2-Parçalı Yapılar (Kenarlar): {results['stats']['num_2_part']}")
    print(f"✨ 3-Parçalı Yapılar (Üçgenler): {results['stats']['num_3_part']}")
    print("="*60)
    
    # 5. Görselleştir
    print("\n🎨 4. Görselleştirme oluşturuluyor...")
    os.makedirs('outputs', exist_ok=True)
    
    try:
        # Üçgenleri göster (en önemli!)
        visualize_matches(
            G,
            results,
            highlight_type='3-part',
            title="Bulunan Üçgen Yapıları",
            save_path='outputs/quick_demo_triangles.png'
        )
        
        # Özet görsel
        create_summary_visualization(
            G,
            results,
            save_path='outputs/quick_demo_summary.png'
        )
        
        print("   ✅ Görseller oluşturuldu!\n")
        
    except Exception as e:
        print(f"   ⚠️  Görselleştirme hatası: {e}")
        print("   (Kod yine de çalışıyor!)\n")
    
    # Başarı mesajı
    print("\n" + "🎉"*30)
    print("BAŞARILI! Kod çalıştı! 🎯")
    print("🎉"*30)
    print("\n📁 Görseller: outputs/ klasöründe")
    print("📊 Kesin arama demosu tamamlandı; GNN başarısı ayrı ölçülmelidir.")
    
    if results['stats']['num_3_part'] > 0:
        print("Üçgenler bulundu; bu çıktı ödev notu değildir.")
    
    print("\n💡 Daha fazla demo için: python demo.py --all")
    print()
    
    return results


if __name__ == "__main__":
    try:
        results = quick_demo()
    except Exception as e:
        print(f"\n❌ HATA: {e}")
        print("\n🔧 Çözüm önerileri:")
        print("1. Kütüphaneleri yükleyin: pip install -r requirements.txt")
        print("2. Python 3.8+ kullanın")
        print("3. networkx yüklü olduğunu kontrol edin: pip install networkx")
        
        import traceback
        traceback.print_exc()
