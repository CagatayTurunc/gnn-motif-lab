"""
Graf Sinir Ağı Modeli
GNN mimarisi - Mesaj iletimi ve graf evrişimi ile düğüm embedding'leri öğrenme
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Optional


class SubgraphGNN(nn.Module):
    """
    Alt graf eşleştirme için GNN modeli.
    
    Mesaj iletimi ve graf evrişimi kullanarak düğüm ve graf seviyesinde
    embedding'ler öğrenir. Bu embedding'ler alt graf izomorfizması için kullanılır.
    """
    
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 64,
        output_dim: int = 32,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_attention: bool = False
    ):
        """
        Args:
            input_dim: Giriş özellik boyutu
            hidden_dim: Gizli katman boyutu
            output_dim: Çıkış embedding boyutu
            num_layers: GNN katman sayısı
            dropout: Dropout oranı
            use_attention: GAT kullan (True) veya GCN (False)
        """
        super(SubgraphGNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_attention = use_attention
        
        # İlk katman - özellik dönüşümü
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        
        # GNN katmanları
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_channels = hidden_dim * 4 if use_attention and i > 0 else hidden_dim
            out_channels = hidden_dim if i < num_layers - 1 else output_dim
            
            if use_attention:
                # Graph Attention Network (GAT)
                conv = GATConv(
                    in_channels,
                    out_channels,
                    heads=4 if i < num_layers - 1 else 1,
                    concat=True if i < num_layers - 1 else False,
                    dropout=dropout
                )
            else:
                # Graph Convolutional Network (GCN)
                conv = GCNConv(in_channels, out_channels)
            
            self.conv_layers.append(conv)
            
            # Batch normalization
            if i < num_layers - 1:
                bn_dim = out_channels * 4 if use_attention and i < num_layers - 1 else out_channels
                self.batch_norms.append(nn.BatchNorm1d(bn_dim))
        
        # Graf seviyesi pooling için MLP
        self.graph_mlp = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        İleri geçiş.
        
        Args:
            x: Düğüm özellikleri [num_nodes, input_dim]
            edge_index: Kenar indeksleri [2, num_edges]
            batch: Batch atamaları [num_nodes]
            
        Returns:
            (node_embeddings, graph_embedding) tuple'ı
        """
        # Giriş dönüşümü
        x = self.input_layer(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # GNN katmanları - Mesaj İletimi
        for i, conv in enumerate(self.conv_layers):
            x = conv(x, edge_index)
            
            # Son katman hariç aktivasyon ve normalizasyon
            if i < len(self.conv_layers) - 1:
                x = self.batch_norms[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Düğüm embedding'leri
        node_embeddings = x
        
        # Graf seviyesi embedding (eğer batch verilmişse)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        # Identical mean + max pooling for standalone and batched graphs.
        graph_embedding = global_mean_pool(x, batch) + global_max_pool(x, batch)
        graph_embedding = self.graph_mlp(graph_embedding)

        return node_embeddings, graph_embedding
    
    def encode_subgraph(self, data: Data) -> torch.Tensor:
        """
        Alt graf için embedding üretir.
        
        Args:
            data: PyG Data objesi
            
        Returns:
            Graf embedding vektörü
        """
        with torch.no_grad():
            _, graph_embedding = self.forward(
                data.x,
                data.edge_index,
                batch=getattr(data, 'batch', None)
            )
        return graph_embedding
    
    def compute_similarity(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        metric: str = 'cosine'
    ) -> torch.Tensor:
        """
        İki embedding arasındaki benzerliği hesaplar.
        
        Args:
            emb1: İlk embedding
            emb2: İkinci embedding
            metric: Benzerlik metriği ('cosine', 'euclidean', 'dot')
            
        Returns:
            Benzerlik skoru
        """
        if metric == 'cosine':
            # Cosine similarity
            similarity = F.cosine_similarity(emb1, emb2, dim=-1)
        elif metric == 'euclidean':
            # Euclidean distance (negatif çünkü benzerlik istiyoruz)
            similarity = -torch.norm(emb1 - emb2, dim=-1)
        elif metric == 'dot':
            # Dot product
            similarity = torch.sum(emb1 * emb2, dim=-1)
        else:
            raise ValueError(f"Bilinmeyen metrik: {metric}")
        
        return similarity


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss - benzer grafları yakın, farklı grafları uzak tutar.
    """
    
    def __init__(self, temperature: float = 0.5):
        """
        Args:
            temperature: Softmax temperature parametresi
        """
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negatives: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            anchor: Anchor embedding [batch_size, dim]
            positive: Pozitif örnekler [batch_size, dim]
            negatives: Negatif örnekler [batch_size, num_negatives, dim]
            
        Returns:
            Loss değeri
        """
        # Pozitif benzerlik
        pos_sim = F.cosine_similarity(anchor, positive, dim=-1) / self.temperature
        
        # Negatif benzerlikler
        anchor_expanded = anchor.unsqueeze(1)  # [batch_size, 1, dim]
        neg_sim = F.cosine_similarity(
            anchor_expanded,
            negatives,
            dim=-1
        ) / self.temperature  # [batch_size, num_negatives]
        
        # LogSumExp trick ile numerik stabilite
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        return loss


class TripletLoss(nn.Module):
    """
    Triplet loss - anchor, positive, negative üçlüleri için.
    """
    
    def __init__(self, margin: float = 1.0):
        """
        Args:
            margin: Triplet loss margin parametresi
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            anchor: Anchor embedding
            positive: Pozitif embedding
            negative: Negatif embedding
            
        Returns:
            Loss değeri
        """
        pos_distance = torch.norm(anchor - positive, dim=-1)
        neg_distance = torch.norm(anchor - negative, dim=-1)
        
        loss = F.relu(pos_distance - neg_distance + self.margin)
        return loss.mean()


def create_model(
    input_dim: int = 1,
    hidden_dim: int = 64,
    output_dim: int = 32,
    num_layers: int = 3,
    model_type: str = 'gcn'
) -> SubgraphGNN:
    """
    Model oluşturma yardımcı fonksiyonu.
    
    Args:
        input_dim: Giriş boyutu
        hidden_dim: Gizli katman boyutu
        output_dim: Çıkış boyutu
        num_layers: Katman sayısı
        model_type: 'gcn' veya 'gat'
        
    Returns:
        SubgraphGNN modeli
    """
    use_attention = (model_type.lower() == 'gat')
    
    model = SubgraphGNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        use_attention=use_attention
    )
    
    return model


class MotifGNN(nn.Module):
    """Learned GIN classifier for induced 1–4 node motif graphs."""
    def __init__(self, hidden_dim=32, num_layers=3):
        super().__init__()
        from torch_geometric.nn import GINConv
        from .motifs import CLASSES
        self.config = dict(hidden_dim=hidden_dim, num_layers=num_layers)
        self.input_layer = nn.Linear(2, hidden_dim)
        self.convs = nn.ModuleList([
            GINConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, hidden_dim)), train_eps=True)
            for _ in range(num_layers)])
        self.graph_mlp = nn.Sequential(nn.Linear(hidden_dim * (num_layers + 1), 64),
                                       nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.classifier = nn.Linear(32, len(CLASSES))

    def forward(self, x, edge_index, batch=None):
        from torch_geometric.nn import global_add_pool
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = F.relu(self.input_layer(x))
        readouts = [global_add_pool(x, batch)]
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            readouts.append(global_add_pool(x, batch))
        embedding = self.graph_mlp(torch.cat(readouts, dim=-1))
        return self.classifier(embedding)


def motif_data(graph):
    """Fresh local features; never mutate the host graph."""
    from .utils import networkx_to_pyg
    data = networkx_to_pyg(graph)
    data.x = torch.cat([torch.ones_like(data.x), data.x / 3.0], dim=1)
    return data


if __name__ == "__main__":
    # Test
    print("🧪 Model testi...")
    
    # Dummy data
    x = torch.randn(10, 1)  # 10 düğüm, 1 özellik
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
    
    # Model oluştur
    model = create_model(input_dim=1, hidden_dim=32, output_dim=16)
    
    # Forward pass
    node_emb, graph_emb = model(x, edge_index)
    
    print(f"✅ Düğüm embeddings shape: {node_emb.shape}")
    print(f"✅ Graf embedding shape: {graph_emb.shape}")
    print("✅ Model testi başarılı!")
