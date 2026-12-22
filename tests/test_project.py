import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import torch
from torch_geometric.data import Batch
from src.model import MotifGNN, create_model, motif_data
from src.motifs import CLASSES, MOTIFS, candidates, exact_matches, match_metrics
from src.utils import networkx_to_pyg, find_triangles
from src.inference import predict_motifs, compare
from src.train import load_trained_model, make_dataset, train_model_simple


class MotifTests(unittest.TestCase):
    def test_triangle_reference_against_bruteforce(self):
        for seed in range(15):
            g = nx.erdos_renyi_graph(14, .3, seed=seed)
            brute = {frozenset(c) for c in itertools.combinations(g, 3) if g.subgraph(c).number_of_edges() == 3}
            self.assertEqual(brute, {frozenset(c) for c in find_triangles(g)})

    def test_mixed_labels_and_empty(self):
        g = nx.Graph([(1, 'a'), ('a', (2,)), ((2,), 1)])
        self.assertEqual(find_triangles(g), [{1, 'a', (2,)}])
        self.assertEqual(find_triangles(nx.Graph()), [])

    def test_candidate_search_is_complete(self):
        g = nx.empty_graph(34)
        g.add_edges_from([(31,32),(32,33),(33,31)])
        domain = candidates(g, 3)
        self.assertEqual(len(domain), 5984)
        self.assertIn((31,32,33), domain)
        with self.assertRaises(ValueError):
            candidates(nx.empty_graph(45), 4)

    def test_exact_all_supported_templates(self):
        for name, (_, template) in MOTIFS.items():
            self.assertEqual(exact_matches(template, name), [set(template)])
        self.assertEqual(exact_matches(nx.complete_graph(4), 'square'), [])

    def test_overlapping_cliques_are_deduplicated(self):
        g = nx.complete_graph(5)
        g.add_edges_from([(n,5) for n in range(4)])
        actual = exact_matches(g, 'clique_4')
        self.assertEqual(len(actual), len({frozenset(c) for c in actual}))
        self.assertEqual(len(actual), 9)

    def test_directed_rejected(self):
        with self.assertRaises(ValueError):
            exact_matches(nx.DiGraph([(0,1)]), 'edge')

    def test_features_are_local_and_do_not_mutate_host(self):
        g = nx.complete_graph(4)
        g.nodes[0]['x'] = 999
        before = dict(g.nodes[0])
        data = networkx_to_pyg(g.subgraph([0,1,2]))
        self.assertTrue(torch.equal(data.x, torch.full((3,1),2.0)))
        self.assertEqual(dict(g.nodes[0]), before)
        self.assertNotIn('x', g.nodes[1])

    def test_gat_dimensions_and_single_batch_pooling(self):
        for kind in ['gat','gcn']:
            model = create_model(hidden_dim=8, output_dim=5, model_type=kind).eval()
            data = networkx_to_pyg(nx.complete_graph(3))
            with torch.no_grad():
                single = model(data.x,data.edge_index)[1]
                batch = Batch.from_data_list([data])
                batched = model(batch.x,batch.edge_index,batch.batch)[1]
            self.assertEqual(single.shape, (1,5))
            torch.testing.assert_close(single,batched)

    def test_graph_embedding_and_classifier_receive_gradients(self):
        model = MotifGNN()
        batch = Batch.from_data_list([motif_data(nx.complete_graph(3)),motif_data(nx.path_graph(3))])
        loss = torch.nn.functional.cross_entropy(model(batch.x,batch.edge_index,batch.batch),torch.tensor([3,0]))
        loss.backward()
        for name in ['graph_mlp.0.weight','classifier.weight','convs.0.nn.0.weight']:
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(),0)

    def test_inference_has_no_exact_match_fallback(self):
        class AlwaysTriangle(torch.nn.Module):
            def forward(self,x,edges,batch):
                logits = torch.zeros(int(batch.max())+1,len(CLASSES))
                logits[:,3] = 12
                return logits
        with patch('src.motifs.exact_matches', side_effect=AssertionError('oracle must not run')):
            output = predict_motifs(AlwaysTriangle(),nx.path_graph(4),'triangle')
        self.assertEqual(len(output['matches']),4)  # All are false positives: no hidden correction.

    def test_empty_inference(self):
        output = predict_motifs(MotifGNN(),nx.empty_graph(2),'triangle')
        self.assertEqual(output['matches'],[])
        self.assertEqual(output['candidates'],0)

    def test_metrics_account_for_negative_candidates(self):
        m=match_metrics([{0,1,2}],[{0,1,2},{0,1,3}],4)
        self.assertEqual(m['precision'],.5)
        self.assertEqual(m['recall'],1)
        self.assertEqual(m['accuracy'],.75)
        self.assertEqual(match_metrics([],[],2)['f1'],1)

    def test_checkpoint_roundtrip_and_permutation(self):
        model,report = load_trained_model()
        self.assertFalse(set(report['train_host_seeds']) & set(report['validation_host_seeds']))
        self.assertFalse(set(report['train_host_seeds']) & set(report['test_host_seeds']))
        self.assertFalse(set(report['validation_host_seeds']) & set(report['test_host_seeds']))
        g=nx.star_graph(3)
        h=nx.relabel_nodes(g,{0:'c',1:'b',2:8,3:'a'})
        with torch.no_grad():
            a,b=motif_data(g),motif_data(h)
            torch.testing.assert_close(model(a.x,a.edge_index),model(b.x,b.edge_index),rtol=1e-4,atol=1e-4)
        result=compare(model,nx.karate_club_graph(),'triangle')
        self.assertEqual(result['candidates'],5984)
        self.assertEqual(len(result['truth']),45)

    def test_training_saves_real_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            model, report=train_model_simple(epochs=2,save_path=path,progress=lambda _:None)
            restored, saved=load_trained_model(path)
            self.assertEqual(len(saved['history']),2)
            for a,b in zip(model.parameters(),restored.parameters()):
                torch.testing.assert_close(a,b)


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        cls.app=app

    def test_custom_graph_and_isolated_nodes(self):
        graph=self.app.build_graph(dict(kind='custom',nodes='F',edges='A B\nB C\nC A'))
        self.assertEqual(len(graph),4)
        result=self.app.analyze(dict(kind='custom',nodes='F',edges='A B\nB C\nC A',method='compare'))
        self.assertEqual(result['exact_count'],1)
        self.assertEqual(result['candidates'],4)
        self.assertTrue(result['complete'])

    def test_validation_and_empty_results(self):
        for params in [dict(kind='custom',edges='A A'),dict(kind='random',n=500),dict(kind='random',p=2),dict(kind='custom',edges='A B C')]:
            with self.assertRaises(ValueError):self.app.build_graph(params)
        result=self.app.analyze(dict(kind='custom',nodes='A B C',method='compare'))
        self.assertEqual(result['exact_count'],0)
        self.assertEqual(result['predicted_count'],0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
