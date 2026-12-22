"""
Görselleştirme Modülü
Alt graf eşleşmelerini güzel ve interaktif şekilde görselleştirme
"""

import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import numpy as np
from typing import Dict, List, Set, Optional, Tuple
import colorsys


def visualize_graph(
    G: nx.Graph,
    title: str = "Graf Yapısı",
    node_size: int = 500,
    with_labels: bool = True,
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None
):
    """
    Temel graf görselleştirmesi.
    
    Args:
        G: NetworkX graf
        title: Başlık
        node_size: Düğüm boyutu
        with_labels: Etiketleri göster
        figsize: Şekil boyutu
        save_path: Kayıt yolu (None ise göster)
    """
    plt.figure(figsize=figsize)
    
    # Layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Grafı çiz
    nx.draw_networkx_nodes(
        G, pos,
        node_color='lightblue',
        node_size=node_size,
        alpha=0.9
    )
    
    nx.draw_networkx_edges(
        G, pos,
        edge_color='gray',
        width=2,
        alpha=0.6
    )
    
    if with_labels:
        nx.draw_networkx_labels(
            G, pos,
            font_size=10,
            font_weight='bold'
        )
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Görsel kaydedildi: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_matches(
    G: nx.Graph,
    results: Dict[str, List],
    highlight_type: str = '3-part',
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12),
    save_path: Optional[str] = None
):
    """
    Alt graf eşleşmelerini renkli olarak görselleştirir.
    HER BİR FARKLI ALT GRAF FARKLI RENKLE İŞARETLENİR!
    
    Args:
        G: Ana graf
        results: find_all_subgraphs() sonuçları
        highlight_type: Vurgulanacak tip ('1-part', '2-part', '3-part')
        title: Başlık
        figsize: Şekil boyutu
        save_path: Kayıt yolu
    """
    if title is None:
        title = f"Alt Graf Eşleşmeleri - {highlight_type.upper()}"
    
    plt.figure(figsize=figsize)
    
    # Layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Renk paleti oluştur - her alt graf için farklı renk
    matches = results.get(highlight_type, [])
    num_matches = len(matches)
    
    if num_matches == 0:
        print(f"⚠️  {highlight_type} türünde eşleşme bulunamadı!")
        visualize_graph(G, title=title, figsize=figsize, save_path=save_path)
        return
    
    # HSV renk uzayında eşit aralıklı renkler
    colors = _generate_colors(num_matches)
    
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
    
    # Her eşleşmeyi farklı renkle vurgula
    for idx, match in enumerate(matches):
        color = colors[idx]
        
        if highlight_type == '1-part':
            # Tekil düğümler
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=[match],
                node_color=[color],
                node_size=500,
                alpha=0.9,
                edgecolors='black',
                linewidths=2
            )
        
        elif highlight_type == '2-part':
            # Kenarlar
            node1, node2 = match
            # Düğümleri çiz
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=[node1, node2],
                node_color=[color],
                node_size=500,
                alpha=0.9,
                edgecolors='black',
                linewidths=2
            )
            # Kenarı kalın çiz
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(node1, node2)],
                edge_color=color,
                width=4,
                alpha=0.9
            )
        
        elif highlight_type == '3-part':
            # Üçgenler - EN ÖNEMLİ KISIM!
            nodes = list(match)
            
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
            
            # Üçgen kenarlarını kalın çiz
            edges = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i+1, len(nodes))]
            nx.draw_networkx_edges(
                G, pos,
                edgelist=edges,
                edge_color=color,
                width=5,
                alpha=0.9
            )
            
            # Üçgenin merkezine numara yaz
            center_x = np.mean([pos[n][0] for n in nodes])
            center_y = np.mean([pos[n][1] for n in nodes])
            plt.text(
                center_x, center_y,
                str(idx + 1),
                fontsize=14,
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
    
    # Başlık ve bilgi
    info_text = f"{num_matches} adet {highlight_type} yapısı bulundu"
    plt.title(f"{title}\n{info_text}", fontsize=16, fontweight='bold', pad=20)
    plt.axis('off')
    
    # Legend ekle
    _add_legend(num_matches, highlight_type)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Görsel kaydedildi: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_all_types(
    G: nx.Graph,
    results: Dict[str, List],
    save_dir: Optional[str] = None
):
    """
    Tüm alt graf türlerini ayrı ayrı görselleştirir.
    
    Args:
        G: Ana graf
        results: find_all_subgraphs() sonuçları
        save_dir: Kayıt klasörü (None ise göster)
    """
    types = ['1-part', '2-part', '3-part']
    
    for subgraph_type in types:
        if results['stats'][f'num_{subgraph_type.replace("-", "_")}'] > 0:
            save_path = f"{save_dir}/{subgraph_type}_matches.png" if save_dir else None
            visualize_matches(
                G,
                results,
                highlight_type=subgraph_type,
                save_path=save_path
            )


def visualize_interactive(
    G: nx.Graph,
    results: Dict[str, List],
    highlight_type: str = '3-part',
    title: str = "İnteraktif Graf Görselleştirmesi"
) -> go.Figure:
    """
    Plotly ile interaktif görselleştirme.
    
    Args:
        G: Ana graf
        results: Sonuçlar
        highlight_type: Vurgulanacak tip
        title: Başlık
        
    Returns:
        Plotly Figure objesi
    """
    # Layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42, dim=2)
    
    # Kenarlar için trace
    edge_trace = go.Scatter(
        x=[],
        y=[],
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines'
    )
    
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace['x'] += tuple([x0, x1, None])
        edge_trace['y'] += tuple([y0, y1, None])
    
    # Düğümler için trace
    node_trace = go.Scatter(
        x=[],
        y=[],
        text=[],
        mode='markers+text',
        hoverinfo='text',
        marker=dict(
            showscale=False,
            colorscale='YlGnBu',
            size=15,
            color=[],
            line_width=2
        ),
        textposition="top center"
    )
    
    # Düğüm pozisyonları ve bilgileri
    for node in G.nodes():
        x, y = pos[node]
        node_trace['x'] += tuple([x])
        node_trace['y'] += tuple([y])
        node_trace['text'] += tuple([str(node)])
    
    # Vurgulanan düğümleri renklendir
    matches = results.get(highlight_type, [])
    highlighted_nodes = set()
    
    if highlight_type == '3-part':
        for match in matches:
            highlighted_nodes.update(match)
    elif highlight_type == '2-part':
        for match in matches:
            highlighted_nodes.update(match)
    elif highlight_type == '1-part':
        highlighted_nodes.update(matches)
    
    # Renkleri ayarla
    for node in G.nodes():
        if node in highlighted_nodes:
            node_trace['marker']['color'] += tuple(['red'])
        else:
            node_trace['marker']['color'] += tuple(['lightblue'])
    
    # Figure oluştur
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=f'{title}<br>{len(matches)} adet {highlight_type} bulundu',
            titlefont_size=16,
            showlegend=False,
            hovermode='closest',
            margin=dict(b=0, l=0, r=0, t=40),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=700
        )
    )
    
    return fig


def create_summary_visualization(
    G: nx.Graph,
    results: Dict[str, List],
    save_path: Optional[str] = None
):
    """
    Tüm sonuçları tek bir görsel halinde özetler.
    
    Args:
        G: Ana graf
        results: Sonuçlar
        save_path: Kayıt yolu
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Layout (tüm subplot'larda aynı)
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # 1. Ana graf
    ax = axes[0, 0]
    plt.sca(ax)
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=300, alpha=0.9)
    nx.draw_networkx_edges(G, pos, edge_color='gray', width=2, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=8)
    ax.set_title(f"Ana Graf\n{G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar", 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # 2. 1-parçalı yapılar
    ax = axes[0, 1]
    plt.sca(ax)
    _draw_subgraph_type(G, pos, results, '1-part', ax)
    
    # 3. 2-parçalı yapılar
    ax = axes[1, 0]
    plt.sca(ax)
    _draw_subgraph_type(G, pos, results, '2-part', ax)
    
    # 4. 3-parçalı yapılar (ÜÇGENLERi!)
    ax = axes[1, 1]
    plt.sca(ax)
    _draw_subgraph_type(G, pos, results, '3-part', ax)
    
    plt.suptitle('Alt Graf İzomorfizması - Tüm Sonuçlar', 
                 fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Özet görsel kaydedildi: {save_path}")
    else:
        plt.show()
    
    plt.close()


def _draw_subgraph_type(G, pos, results, subgraph_type, ax):
    """Yardımcı fonksiyon - belirli bir alt graf türünü çizer."""
    matches = results.get(subgraph_type, [])
    num_matches = len(matches)
    
    # Temel graf
    nx.draw_networkx_nodes(G, pos, node_color='lightgray', 
                          node_size=200, alpha=0.3, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='gray', 
                          width=1, alpha=0.2, ax=ax)
    
    if num_matches > 0:
        colors = _generate_colors(min(num_matches, 20))  # Max 20 renk
        
        for idx, match in enumerate(matches[:20]):  # İlk 20 eşleşme
            color = colors[idx % len(colors)]
            
            if subgraph_type == '1-part':
                nx.draw_networkx_nodes(G, pos, nodelist=[match],
                                      node_color=[color], node_size=400, 
                                      edgecolors='black', linewidths=2, ax=ax)
            
            elif subgraph_type == '2-part':
                node1, node2 = match
                nx.draw_networkx_nodes(G, pos, nodelist=[node1, node2],
                                      node_color=[color], node_size=400,
                                      edgecolors='black', linewidths=2, ax=ax)
                nx.draw_networkx_edges(G, pos, edgelist=[(node1, node2)],
                                      edge_color=color, width=3, ax=ax)
            
            elif subgraph_type == '3-part':
                nodes = list(match)
                nx.draw_networkx_nodes(G, pos, nodelist=nodes,
                                      node_color=[color] * len(nodes), 
                                      node_size=400,
                                      edgecolors='black', linewidths=2, ax=ax)
                edges = [(nodes[i], nodes[j]) 
                        for i in range(len(nodes)) 
                        for j in range(i+1, len(nodes))]
                nx.draw_networkx_edges(G, pos, edgelist=edges,
                                      edge_color=color, width=3, ax=ax)
    
    nx.draw_networkx_labels(G, pos, font_size=7, ax=ax)
    ax.set_title(f"{subgraph_type.upper()}\n{num_matches} adet bulundu",
                fontsize=12, fontweight='bold')
    ax.axis('off')


def _generate_colors(n: int) -> List[str]:
    """n adet farklı renk üretir (HSV renk uzayında)."""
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


def _add_legend(num_matches: int, match_type: str):
    """Legend ekler."""
    legend_text = f"Toplam {num_matches} eşleşme\n"
    legend_text += f"Her renk farklı bir {match_type} yapısını gösterir"
    
    plt.text(
        0.02, 0.98,
        legend_text,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    )


if __name__ == "__main__":
    # Test
    print("🧪 Görselleştirme testi...")
    
    G = nx.karate_club_graph()
    
    from .subgraph_matcher import create_matcher
    matcher = create_matcher()
    results = matcher.find_all_subgraphs(G)
    
    print("\n📊 Görselleştirmeler oluşturuluyor...")
    visualize_matches(G, results, highlight_type='3-part')
    
    print("✅ Test başarılı!")
