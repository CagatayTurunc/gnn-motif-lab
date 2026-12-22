#!/usr/bin/env python3
"""
Basit Test - Sadece NetworkX ile çalışır
PyTorch/PyG gerektirmez; GNN başarısını ölçmez.
"""

import networkx as nx
import sys
import os

print("\n" + "="*70)
print("🧪 BASİT TEST - GNN OLMADAN (KESİN REFERANS)")
print("="*70 + "\n")

# 1. Graf oluştur
print("📊 1. Graf oluşturuluyor...")
G = nx.karate_club_graph()
print(f"   ✅ {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar\n")

# 2. Üçgenleri bul (NetworkX fonksiyonu)
print("🔍 2. Üçgenler aranıyor...")

def find_all_triangles(G):
    """Grafdaki tüm üçgenleri bulur."""
    from src.motifs import exact_matches
    return exact_matches(G, 'triangle')

triangles = find_all_triangles(G)
print(f"   ✅ {len(triangles)} üçgen bulundu!\n")

# 3. İlk 5 üçgeni göster
print("🔺 3. İlk 5 üçgen:")
for i, triangle in enumerate(triangles[:5], 1):
    print(f"   {i}. {sorted(triangle)}")

# 4. İstatistikler
print("\n📊 4. Graf İstatistikleri:")
print(f"   • Toplam düğüm: {G.number_of_nodes()}")
print(f"   • Toplam kenar: {G.number_of_edges()}")
print(f"   • Toplam üçgen: {len(triangles)}")
print(f"   • Clustering katsayısı: {nx.average_clustering(G):.4f}")
print(f"   • Graf yoğunluğu: {nx.density(G):.4f}")

# 5. Sonuç
print("\n" + "="*70)
print("✅ TEST BAŞARILI!")
print("="*70)
print("\n📊 Sonuç:")
print(f"   • Kod çalıştı: ✅")
print(f"   • Üçgenler bulundu: ✅ ({len(triangles)} adet)")
print(f"   • Fonksiyonel: ✅")
print("\nBu demo GNN başarısını veya ödev notunu ölçmez.")

# Sonuçları kaydet
try:
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/test_results.txt', 'w') as f:
        f.write(f"Karate Club Graf Test Sonuçları\n")
        f.write(f"=" * 50 + "\n")
        f.write(f"Düğüm sayısı: {G.number_of_nodes()}\n")
        f.write(f"Kenar sayısı: {G.number_of_edges()}\n")
        f.write(f"Üçgen sayısı: {len(triangles)}\n")
        f.write(f"\nBulunan Üçgenler:\n")
        for i, t in enumerate(triangles, 1):
            f.write(f"{i}. {sorted(t)}\n")
    print("📁 Sonuçlar kaydedildi: outputs/test_results.txt")
except Exception as e:
    print(f"⚠️  Kayıt hatası (önemli değil): {e}")

print()
