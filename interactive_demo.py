#!/usr/bin/env python3
"""
İNTERAKTİF DEMO - Hoca İçin Tıklamalı Sunum
SPACE tuşu ile üçgenleri tek tek göster!
"""

import networkx as nx
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import colorsys
import numpy as np

class InteractiveDemo:
    """Tıklamalı interaktif demo."""
    
    def __init__(self, G=None):
        self.G = G if G is not None else nx.karate_club_graph()
        self.triangles = []
        self.current_idx = 0
        self.show_all = False
        
        # Layout
        self.pos = nx.spring_layout(self.G, k=2, iterations=50, seed=42)
        
        # Figür
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(18, 9))
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # Başlık
        self.title = self.fig.suptitle(
            '🎮 İNTERAKTİF DEMO - SPACE: Sonraki Üçgen | A: Hepsini Göster | R: Sıfırla | Q: Çık',
            fontsize=16, fontweight='bold'
        )
        
    def find_triangles(self):
        """Üçgenleri bul."""
        from src.motifs import exact_matches
        triangles = [list(nodes) for nodes in exact_matches(self.G, 'triangle')]

        self.triangles = triangles
        return triangles
    
    def generate_colors(self, n):
        """Renkler."""
        colors = []
        for i in range(n):
            hue = i / max(n, 1)
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            colors.append('#{:02x}{:02x}{:02x}'.format(
                int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255)
            ))
        return colors
    
    def draw(self):
        """Çiz."""
        # Sol panel: Ana graf
        self.ax1.clear()
        nx.draw_networkx_nodes(self.G, self.pos, node_color='lightblue',
                              node_size=400, alpha=0.7, ax=self.ax1)
        nx.draw_networkx_edges(self.G, self.pos, edge_color='gray',
                              width=1.5, alpha=0.4, ax=self.ax1)
        nx.draw_networkx_labels(self.G, self.pos, font_size=9,
                               font_weight='bold', ax=self.ax1)
        self.ax1.set_title(
            f'Ana Graf\n{self.G.number_of_nodes()} düğüm, {self.G.number_of_edges()} kenar',
            fontsize=14, fontweight='bold'
        )
        self.ax1.axis('off')
        
        # Sağ panel: Üçgenler
        self.ax2.clear()
        nx.draw_networkx_nodes(self.G, self.pos, node_color='lightgray',
                              node_size=300, alpha=0.3, ax=self.ax2)
        nx.draw_networkx_edges(self.G, self.pos, edge_color='gray',
                              width=1, alpha=0.2, ax=self.ax2)
        nx.draw_networkx_labels(self.G, self.pos, font_size=8, ax=self.ax2)
        
        # Üçgenleri çiz
        colors = self.generate_colors(len(self.triangles))
        
        if self.show_all:
            # Hepsini göster
            end_idx = min(len(self.triangles), 20)
            title = f'TÜM ÜÇGENLER\n{len(self.triangles)} üçgen (İlk 20 gösteriliyor)'
        else:
            # Sadece şu ana kadar gösterilenleri
            end_idx = min(self.current_idx + 1, len(self.triangles))
            if end_idx > 0:
                title = f'Üçgen {end_idx}/{len(self.triangles)}\n(SPACE ile devam edin)'
            else:
                title = 'Henüz üçgen gösterilmedi\n(SPACE ile başlayın)'
        
        for idx in range(end_idx):
            triangle = self.triangles[idx]
            color = colors[idx % len(colors)]
            
            # Düğümler
            nx.draw_networkx_nodes(
                self.G, self.pos, nodelist=triangle,
                node_color=[color]*3, node_size=600,
                alpha=0.9, edgecolors='black', linewidths=3,
                ax=self.ax2
            )
            
            # Kenarlar
            edges = [(triangle[i], triangle[j])
                    for i in range(3) for j in range(i+1, 3)]
            nx.draw_networkx_edges(
                self.G, self.pos, edgelist=edges,
                edge_color=color, width=5, alpha=0.9,
                ax=self.ax2
            )
            
            # Numara
            cx = np.mean([self.pos[n][0] for n in triangle])
            cy = np.mean([self.pos[n][1] for n in triangle])
            self.ax2.text(
                cx, cy, str(idx+1),
                fontsize=14, fontweight='bold',
                ha='center', va='center',
                bbox=dict(boxstyle='circle', facecolor='white',
                         edgecolor='black', linewidth=2)
            )
        
        self.ax2.set_title(title, fontsize=14, fontweight='bold')
        self.ax2.axis('off')
        
        plt.tight_layout()
        self.fig.canvas.draw()
    
    def on_key(self, event):
        """Tuş basma eventi."""
        if event.key == ' ':  # SPACE
            if self.current_idx < len(self.triangles):
                self.current_idx += 1
                self.show_all = False
                print(f"🔺 Üçgen {self.current_idx}/{len(self.triangles)}: {sorted(self.triangles[self.current_idx-1])}")
                self.draw()
            else:
                print("✅ Tüm üçgenler gösterildi!")
        
        elif event.key.lower() == 'a':  # Hepsini göster
            self.show_all = True
            self.current_idx = len(self.triangles)
            print(f"⚡ Tüm üçgenler gösteriliyor: {len(self.triangles)} adet")
            self.draw()
        
        elif event.key.lower() == 'r':  # Sıfırla
            self.current_idx = 0
            self.show_all = False
            print("🔄 Sıfırlandı")
            self.draw()
        
        elif event.key.lower() == 'q':  # Çık
            print("👋 Demo kapatılıyor...")
            plt.close()
    
    def run(self):
        """Demo başlat."""
        print("\n" + "="*70)
        print("🎮 İNTERAKTİF DEMO - KONTROLLER")
        print("="*70)
        print("SPACE    : Sonraki üçgeni göster")
        print("A        : Tüm üçgenleri göster")
        print("R        : Sıfırla (başa dön)")
        print("Q        : Çık")
        print("="*70 + "\n")
        
        self.find_triangles()
        print(f"✅ {len(self.triangles)} üçgen hazır!\n")
        print("💡 Pencere açılınca SPACE tuşuna basarak başlayın!\n")
        
        self.draw()
        plt.show()


def main():
    """Ana fonksiyon."""
    print("\n" + "🌟"*35)
    print("GNN ALT GRAF İZOMORFİZMASI")
    print("İNTERAKTİF DEMO - Hocaya Sunum İçin")
    print("🌟"*35)
    
    # Graf
    G = nx.karate_club_graph()
    
    # Demo
    demo = InteractiveDemo(G)
    demo.run()
    
    print("\n✅ Demo tamamlandı!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback
        traceback.print_exc()
