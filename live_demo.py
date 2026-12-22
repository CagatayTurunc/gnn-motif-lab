#!/usr/bin/env python3
"""
CANLI DEMO - Hocaya Sunum İçin İnteraktif Görselleştirme
Grafı adım adım analiz eder ve üçgenleri canlı gösterir!
"""

import networkx as nx
import matplotlib
matplotlib.use('TkAgg')  # İnteraktif backend
import matplotlib.pyplot as plt
import colorsys
import time
from matplotlib.animation import FuncAnimation
import numpy as np

class LiveSubgraphDemo:
    """Canlı alt graf demo sistemi."""
    
    def __init__(self, G=None):
        """
        Args:
            G: NetworkX graf (None ise Karate Club kullanılır)
        """
        self.G = G if G is not None else nx.karate_club_graph()
        self.triangles = []
        self.current_triangle_idx = 0
        self.pos = None
        
        # Figür ayarları
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(18, 8))
        self.fig.suptitle('🔍 Kesin Üçgen Araması - CANLI DEMO', 
                         fontsize=18, fontweight='bold')
        
    def find_triangles(self):
        """Tüm üçgenleri bul."""
        print("🔍 Üçgenler aranıyor...")
        from src.motifs import exact_matches
        triangles = [list(nodes) for nodes in exact_matches(self.G, 'triangle')]

        self.triangles = triangles
        print(f"✅ {len(triangles)} üçgen bulundu!")
        return triangles
    
    def setup_layout(self):
        """Graf layout'unu hazırla."""
        self.pos = nx.spring_layout(self.G, k=2, iterations=50, seed=42)
    
    def draw_base_graph(self, ax, title="Ana Graf"):
        """Temel grafı çiz."""
        ax.clear()
        
        # Düğümler
        nx.draw_networkx_nodes(
            self.G, self.pos,
            node_color='lightblue',
            node_size=400,
            alpha=0.7,
            ax=ax
        )
        
        # Kenarlar
        nx.draw_networkx_edges(
            self.G, self.pos,
            edge_color='gray',
            width=1.5,
            alpha=0.4,
            ax=ax
        )
        
        # Etiketler
        nx.draw_networkx_labels(
            self.G, self.pos,
            font_size=9,
            font_weight='bold',
            ax=ax
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
        ax.axis('off')
    
    def highlight_triangle(self, ax, triangle_idx, all_triangles=False):
        """Belirli bir üçgeni vurgula."""
        if triangle_idx >= len(self.triangles):
            return
        
        self.draw_base_graph(ax, f"Bulunan Üçgenler: {triangle_idx + 1}/{len(self.triangles)}")
        
        # Renkler
        colors = self.generate_colors(len(self.triangles))
        
        # Gösterilecek üçgenler
        if all_triangles:
            triangles_to_show = list(range(min(triangle_idx + 1, 20)))
        else:
            triangles_to_show = [triangle_idx]
        
        for idx in triangles_to_show:
            if idx >= len(self.triangles):
                break
                
            triangle = self.triangles[idx]
            color = colors[idx % len(colors)]
            
            # Düğümleri vurgula
            nx.draw_networkx_nodes(
                self.G, self.pos,
                nodelist=triangle,
                node_color=[color] * len(triangle),
                node_size=600,
                alpha=0.9,
                edgecolors='black',
                linewidths=3,
                ax=ax
            )
            
            # Kenarları kalın çiz
            edges = [(triangle[i], triangle[j]) 
                    for i in range(len(triangle)) 
                    for j in range(i+1, len(triangle))]
            nx.draw_networkx_edges(
                self.G, self.pos,
                edgelist=edges,
                edge_color=color,
                width=5,
                alpha=0.9,
                ax=ax
            )
            
            # Son üçgene numara ekle
            if idx == triangle_idx:
                center_x = np.mean([self.pos[n][0] for n in triangle])
                center_y = np.mean([self.pos[n][1] for n in triangle])
                ax.text(
                    center_x, center_y,
                    str(idx + 1),
                    fontsize=16,
                    fontweight='bold',
                    ha='center',
                    va='center',
                    bbox=dict(boxstyle='circle', facecolor='white', 
                             edgecolor='black', linewidth=2)
                )
    
    def generate_colors(self, n):
        """n adet farklı renk üret."""
        colors = []
        for i in range(n):
            hue = i / max(n, 1)
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            hex_color = '#{:02x}{:02x}{:02x}'.format(
                int(rgb[0] * 255),
                int(rgb[1] * 255),
                int(rgb[2] * 255)
            )
            colors.append(hex_color)
        return colors
    
    def run_step_by_step(self):
        """Adım adım üçgenleri göster."""
        print("\n" + "="*70)
        print("🎬 CANLI DEMO BAŞLIYOR - Her üçgen tek tek gösterilecek!")
        print("="*70 + "\n")
        
        # Hazırlık
        self.find_triangles()
        self.setup_layout()
        
        # Sol panel: Ana graf (sabit)
        self.draw_base_graph(
            self.ax1, 
            f"Ana Graf\n{self.G.number_of_nodes()} düğüm, {self.G.number_of_edges()} kenar"
        )
        
        # Animasyon için fonksiyon
        def update(frame):
            if frame < len(self.triangles):
                # Sağ panel: Üçgenleri göster
                self.highlight_triangle(self.ax2, frame, all_triangles=True)
                
                # Konsola yazdır
                triangle = self.triangles[frame]
                print(f"🔺 Üçgen {frame + 1}/{len(self.triangles)}: {sorted(triangle)}")
                
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
            
            return self.ax2,
        
        # Animasyon başlat
        anim = FuncAnimation(
            self.fig, 
            update, 
            frames=len(self.triangles),
            interval=1000,  # Her üçgen için 1 saniye
            repeat=False
        )
        
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*70)
        print("✅ DEMO TAMAMLANDI!")
        print(f"📊 Toplam {len(self.triangles)} üçgen gösterildi")
        print("="*70 + "\n")
    
    def run_fast_demo(self):
        """Hızlı demo - hepsini birden göster."""
        print("\n" + "="*70)
        print("⚡ HIZLI DEMO - Tüm üçgenler birlikte!")
        print("="*70 + "\n")
        
        # Hazırlık
        self.find_triangles()
        self.setup_layout()
        
        # Sol panel: Ana graf
        self.draw_base_graph(
            self.ax1,
            f"Ana Graf\n{self.G.number_of_nodes()} düğüm, {self.G.number_of_edges()} kenar"
        )
        
        # Sağ panel: Tüm üçgenler
        self.ax2.clear()
        self.draw_base_graph(self.ax2, f"Bulunan Üçgenler: {len(self.triangles)} adet")
        
        # Renkler
        colors = self.generate_colors(len(self.triangles))
        
        # Tüm üçgenleri çiz (ilk 20)
        for idx, triangle in enumerate(self.triangles[:20]):
            color = colors[idx % len(colors)]
            
            # Düğümler
            nx.draw_networkx_nodes(
                self.G, self.pos,
                nodelist=triangle,
                node_color=[color] * len(triangle),
                node_size=600,
                alpha=0.9,
                edgecolors='black',
                linewidths=3,
                ax=self.ax2
            )
            
            # Kenarlar
            edges = [(triangle[i], triangle[j]) 
                    for i in range(len(triangle)) 
                    for j in range(i+1, len(triangle))]
            nx.draw_networkx_edges(
                self.G, self.pos,
                edgelist=edges,
                edge_color=color,
                width=5,
                alpha=0.9,
                ax=self.ax2
            )
            
            # Numara
            center_x = np.mean([self.pos[n][0] for n in triangle])
            center_y = np.mean([self.pos[n][1] for n in triangle])
            self.ax2.text(
                center_x, center_y,
                str(idx + 1),
                fontsize=12,
                fontweight='bold',
                ha='center',
                va='center',
                bbox=dict(boxstyle='circle', facecolor='white',
                         edgecolor='black', linewidth=2)
            )
        
        plt.tight_layout()
        plt.show()
        
        print(f"✅ {len(self.triangles)} üçgen gösterildi!")


def main():
    """Ana demo fonksiyonu."""
    import sys
    
    print("\n" + "🌟"*35)
    print("GNN ALT GRAF İZOMORFİZMASI - CANLI DEMO")
    print("Hocaya Sunum İçin İnteraktif Görselleştirme")
    print("🌟"*35 + "\n")
    
    print("Demo Seçenekleri:")
    print("1. ⚡ HIZLI DEMO - Tüm üçgenler birlikte (ÖNERİLEN)")
    print("2. 🎬 ADIM ADIM - Her üçgen tek tek (Uzun sürer)")
    print()
    
    choice = input("Seçiminiz (1 veya 2, Enter=1): ").strip() or "1"
    
    # Graf oluştur
    G = nx.karate_club_graph()
    
    # Demo başlat
    demo = LiveSubgraphDemo(G)
    
    if choice == "2":
        print("\n⏳ Adım adım demo başlıyor... (Her üçgen 1 saniye)")
        print("💡 Pencereyi kapatmayın, otomatik ilerleyecek!\n")
        demo.run_step_by_step()
    else:
        print("\n⚡ Hızlı demo başlıyor...\n")
        demo.run_fast_demo()
    
    print("\n🎉 Demo bitti! Pencereyi kapatabilirsiniz.")
    print("\n💡 İpucu: Hocaya sunarken 'Hızlı Demo' (1) yeterli!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo durduruldu.")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        print("\n🔧 Çözüm: matplotlib'in TkAgg backend'i yüklü değilse:")
        print("   pip install matplotlib")
