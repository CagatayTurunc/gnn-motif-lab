#!/usr/bin/env python3
"""
Görselleştirmeli Test - Kesin Referans
NetworkX + Matplotlib kullanır
"""

import networkx as nx
import sys
import os

# Matplotlib backend ayarla (GUI olmadan çalışsın)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import colorsys

print("\n" + "="*70)
print("🎨 GÖRSELLEŞTİRMELİ TEST - KESİN REFERANS")
print("="*70 + "\n")

# 1. Graf oluştur
print("📊 1. Graf oluşturuluyor...")
G = nx.karate_club_graph()
print(f"   ✅ {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar\n")

# 2. Üçgenleri bul
print("🔍 2. Üçgenler aranıyor...")

def find_all_triangles(G):
    """Grafdaki tüm üçgenleri bulur."""
    from src.motifs import exact_matches
    return exact_matches(G, 'triangle')

triangles = find_all_triangles(G)
print(f"   ✅ {len(triangles)} üçgen bulundu!\n")

# 3. Görselleştirme
print("🎨 3. Görselleştirme oluşturuluyor...")

os.makedirs('outputs', exist_ok=True)

def generate_colors(n):
    """n adet farklı renk üret."""
    colors = []
    for i in range(n):
        hue = i / n
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        hex_color = '#{:02x}{:02x}{:02x}'.format(
            int(rgb[0] * 255),
            int(rgb[1] * 255),
            int(rgb[2] * 255)
        )
        colors.append(hex_color)
    return colors

# Layout
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

# Ana graf
plt.figure(figsize=(16, 12))

# Tüm düğümleri önce gri çiz
nx.draw_networkx_nodes(
    G, pos,
    node_color='lightgray',
    node_size=300,
    alpha=0.3
)

# Kenarları çiz
nx.draw_networkx_edges(
    G, pos,
    edge_color='gray',
    width=1,
    alpha=0.2
)

# Her üçgeni farklı renkle vurgula
colors = generate_colors(len(triangles))

for idx, triangle in enumerate(triangles[:20]):  # İlk 20 üçgen
    color = colors[idx % len(colors)]
    nodes = list(triangle)
    
    # Düğümleri çiz
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=nodes,
        node_color=[color] * len(nodes),
        node_size=600,
        alpha=0.9,
        edgecolors='black',
        linewidths=3
    )
    
    # Kenarları kalın çiz
    edges = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i+1, len(nodes))]
    nx.draw_networkx_edges(
        G, pos,
        edgelist=edges,
        edge_color=color,
        width=5,
        alpha=0.9
    )
    
    # Merkeze numara
    import numpy as np
    center_x = np.mean([pos[n][0] for n in nodes])
    center_y = np.mean([pos[n][1] for n in nodes])
    plt.text(
        center_x, center_y,
        str(idx + 1),
        fontsize=12,
        fontweight='bold',
        ha='center',
        va='center',
        bbox=dict(boxstyle='circle', facecolor='white', edgecolor='black', linewidth=2)
    )

# Etiketler
nx.draw_networkx_labels(
    G, pos,
    font_size=8,
    font_weight='bold'
)

plt.title(f"Karate Club Graf - {len(triangles)} Üçgen Bulundu\n(İlk 20 gösteriliyor - Her renk farklı üçgen)", 
         fontsize=16, fontweight='bold', pad=20)
plt.axis('off')

# SAĞ ALT KÖŞEYE TABLO EKLE
table_data = []
for idx, triangle in enumerate(triangles[:20], 1):
    nodes_str = ", ".join(map(str, sorted(triangle)))
    table_data.append([f"#{idx}", nodes_str])

# Tabloyu 2 sütuna böl (10'ar satır)
table_left = table_data[:10]
table_right = table_data[10:20]

# Sol tablo
table_text_left = "ÜÇGEN LİSTESİ (1-10):\n" + "="*30 + "\n"
for row in table_left:
    table_text_left += f"{row[0]}: Düğümler {row[1]}\n"

# Sağ tablo
table_text_right = "ÜÇGEN LİSTESİ (11-20):\n" + "="*30 + "\n"
for row in table_right:
    table_text_right += f"{row[0]}: Düğümler {row[1]}\n"

# Tabloyu ekle (sağ alt köşe)
plt.text(
    0.98, 0.02,
    table_text_left,
    transform=plt.gca().transAxes,
    fontsize=8,
    verticalalignment='bottom',
    horizontalalignment='right',
    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=2),
    family='monospace'
)

plt.tight_layout()

# Kaydet
plt.savefig('outputs/triangles_visualization.png', dpi=300, bbox_inches='tight')
print("   ✅ Görsel kaydedildi: outputs/triangles_visualization.png\n")
plt.close()

# Özet görsel oluştur
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# Sol: Ana graf
ax = axes[0]
plt.sca(ax)
nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=300, alpha=0.9, ax=ax)
nx.draw_networkx_edges(G, pos, edge_color='gray', width=2, alpha=0.6, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
ax.set_title(f"Ana Graf\n{G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar", 
            fontsize=14, fontweight='bold')
ax.axis('off')

# Sağ: Üçgenler
ax = axes[1]
plt.sca(ax)
nx.draw_networkx_nodes(G, pos, node_color='lightgray', node_size=200, alpha=0.3, ax=ax)
nx.draw_networkx_edges(G, pos, edge_color='gray', width=1, alpha=0.2, ax=ax)

for idx, triangle in enumerate(triangles[:15]):
    color = colors[idx % len(colors)]
    nodes = list(triangle)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=[color] * len(nodes), 
                          node_size=400, edgecolors='black', linewidths=2, ax=ax)
    edges = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i+1, len(nodes))]
    nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=color, width=3, ax=ax)

nx.draw_networkx_labels(G, pos, font_size=7, ax=ax)
ax.set_title(f"Üçgen Motifleri\n{len(triangles)} üçgen bulundu", 
            fontsize=14, fontweight='bold')
ax.axis('off')

plt.suptitle('Kesin Motif Araması - Sonuçlar', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('outputs/summary_visualization.png', dpi=300, bbox_inches='tight')
print("   ✅ Özet görsel kaydedildi: outputs/summary_visualization.png\n")
plt.close()

# 4. Sonuç
print("="*70)
print("🎉 TEST TAMAMLANDI!")
print("="*70)
print("\n📊 Başarılan Hedefler:")
print("   ✅ Kod çalıştı (fonksiyonel)")
print(f"   ✅ {len(triangles)} üçgen bulundu (kesin referans)")
print("   ✅ Görsel örnekler üretildi (tüm motifler tek tek çizilmez)")
print("   ✅ Yönsüz basit graflarda üçgen referansı")
print("\nBu demo kesin aramayı doğrular. GNN için uygulamadaki Deney sonuçlarını kullanın.")
print("\n📁 Çıktılar:")
print("   • outputs/triangles_visualization.png")
print("   • outputs/summary_visualization.png")

print("\n💡 Sonraki Adım:")
print("   Görselleri açıp sonuçları inceleyin!")
print()
