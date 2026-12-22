"""Supervised motif training with disjoint synthetic host seeds."""
import argparse
import itertools
import json
import random
import time
from pathlib import Path
import networkx as nx
import torch
from torch_geometric.loader import DataLoader
from .model import MotifGNN, motif_data
from .motifs import CLASSES, topology_label

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'models' / 'motif_gnn.pt'


def make_dataset(seed, per_class=72):
    """Repeated motif classes across splits are intentional; hosts are disjoint.
    This tests transfer to new hosts, not generalization to unseen motif types.
    """
    rng = random.Random(seed)
    pools = [[] for _ in CLASSES]
    host_seeds = [seed * 100 + i for i in range(12)]
    for i, host_seed in enumerate(host_seeds):
        host = nx.erdos_renyi_graph(9, [0.18, 0.4, 0.65, 0.88][i % 4], seed=host_seed)
        for size in (1, 2, 3, 4):
            for nodes in itertools.combinations(host.nodes(), size):
                graph = host.subgraph(nodes).copy()
                pools[topology_label(graph)].append(graph)
    samples = []
    for label, pool in enumerate(pools):
        if not pool:
            raise RuntimeError(f'No samples for {CLASSES[label]}')
        for _ in range(per_class):
            graph = rng.choice(pool)
            order = list(graph.nodes())
            rng.shuffle(order)
            graph = nx.relabel_nodes(graph, {n: j for j, n in enumerate(order)})
            data = motif_data(graph)
            data.y = torch.tensor([label], dtype=torch.long)
            samples.append(data)
    rng.shuffle(samples)
    return samples, host_seeds


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss, correct, count = 0.0, 0, 0
    confusion = [[0 for _ in CLASSES] for _ in CLASSES]
    for batch in loader:
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss += torch.nn.functional.cross_entropy(logits, batch.y, reduction='sum').item()
        predictions = logits.argmax(-1)
        correct += int((predictions == batch.y).sum())
        count += len(batch.y)
        for truth, prediction in zip(batch.y.tolist(), predictions.tolist()):
            confusion[truth][prediction] += 1
    return dict(loss=loss / count, accuracy=correct / count, samples=count, confusion=confusion)


def load_trained_model(path=DEFAULT_MODEL):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'motif-gin-v1':
        raise ValueError('Bu dosya motif sınıflandırıcısı değil. Yeniden eğitin.')
    model = MotifGNN(**checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['report']


def train_model_simple(epochs=100, batch_size=64, save_path=DEFAULT_MODEL,
                       device='cpu', learning_rate=0.003, seed=42, progress=None):
    if device != 'cpu':
        raise ValueError('Bu tekrar üretilebilir sunum sürümü CPU kullanır.')
    if not 1 <= epochs <= 300:
        raise ValueError('Epoch sayısı 1–300 arasında olmalı.')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train, train_seeds = make_dataset(101)
    val, val_seeds = make_dataset(202, per_class=24)
    test, test_seeds = make_dataset(303, per_class=32)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size)
    model = MotifGNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history, best_loss, best_state = [], float('inf'), None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total, correct = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = torch.nn.functional.cross_entropy(logits, batch.y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch.y)
            correct += int((logits.argmax(-1) == batch.y).sum())
        validation = evaluate(model, val_loader)
        row = dict(epoch=epoch, train_loss=total / len(train), val_loss=validation['loss'],
                   train_accuracy=correct / len(train), val_accuracy=validation['accuracy'])
        history.append(row)
        if validation['loss'] < best_loss:
            best_loss = validation['loss']
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if progress:
            progress(dict(row, epochs=epochs))
        elif epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} loss={row['train_loss']:.4f} val={row['val_loss']:.4f} val_acc={row['val_accuracy']:.3f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    # Test is evaluated only after validation-based checkpoint selection.
    report = dict(format='motif-gin-v1', classes=CLASSES, seed=seed, epochs=epochs,
                  learning_rate=learning_rate, batch_size=batch_size, history=history,
                  train_samples=len(train), validation_samples=len(val),
                  train_host_seeds=train_seeds, validation_host_seeds=val_seeds, test_host_seeds=test_seeds,
                  test=evaluate(model, DataLoader(test, batch_size=batch_size)),
                  duration_seconds=time.perf_counter() - start,
                  scope='1–4 düğümlü yönsüz basit graflarda sabit motif sınıfları. Ayrı host graflar; görülmemiş motif türlerine genelleme iddiası yok.')
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(format='motif-gin-v1', config=model.config,
                    model_state_dict=model.state_dict(), report=report), temporary)
    temporary.replace(path)
    path.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return model, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GIN motif sınıflandırıcısını eğit')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--save_path', default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    _, report = train_model_simple(epochs=args.epochs, batch_size=args.batch_size,
                                   learning_rate=args.lr, seed=args.seed, device=args.device,
                                   save_path=args.save_path)
    print(json.dumps(report['test'], indent=2))
