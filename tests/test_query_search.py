"""Independent brute-force references for matching, edit costs and rooted roles."""
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import torch
from src.query_search import search_subgraphs, rooted_neighborhoods
from src.query_service import run_search, run_roles, planted_host
from src.query_model import QueryRanker,graph_data,load_ranker,train_ranker
from torch_geometric.data import Batch


def brute(host,query,tolerance,root=None):
    q=list(query)
    results={}
    for nodes in itertools.combinations(host,len(query)):
        best=float('inf')
        for permutation in itertools.permutations(nodes):
            mapping=dict(zip(q,permutation))
            if root and mapping[root[0]]!=root[1]:continue
            cost=sum(query.has_edge(a,b)!=host.has_edge(mapping[a],mapping[b]) for a,b in itertools.combinations(q,2))
            best=min(best,cost)
        if best<=tolerance:results[frozenset(nodes)]=best
    return results


class QuerySearchTests(unittest.TestCase):
    def test_arbitrary_shapes_against_vf2(self):
        for seed in range(10):
            host=nx.erdos_renyi_graph(10,.3,seed=seed)
            query=nx.path_graph(5) if seed%2 else nx.house_graph()
            result=search_subgraphs(host,query)
            expected={frozenset(m) for m in nx.algorithms.isomorphism.GraphMatcher(host,query).subgraph_isomorphisms_iter()}
            self.assertTrue(result['complete'])
            self.assertEqual({frozenset(m['nodes']) for m in result['matches']},expected)

    def test_approximate_minimum_edit_distance(self):
        for seed in range(6):
            host=nx.erdos_renyi_graph(7,.35,seed=seed)
            query=nx.path_graph(4) if seed%2 else nx.star_graph(3)
            result=search_subgraphs(host,query,max_edits=2)
            self.assertTrue(result['complete'])
            self.assertEqual({frozenset(m['nodes']):m['edits'] for m in result['matches']},brute(host,query,2))
            for m in result['matches']:
                self.assertEqual(len(m['edge_changes']),m['edits'])
                self.assertTrue(m['distance_certified'])

    def test_disconnected_query_and_mixed_labels(self):
        host=nx.Graph([(1,'a'),('a',('b',)),(('b',),3)])
        host.add_node('isolated')
        query=nx.empty_graph(3)
        result=search_subgraphs(host,query)
        self.assertEqual({frozenset(m['nodes']):m['edits'] for m in result['matches']},brute(host,query,0))

    def test_neural_order_without_pool_preserves_exact_results(self):
        host=nx.complete_graph(7)
        query=nx.complete_graph(4)
        plain=search_subgraphs(host,query)
        guided=search_subgraphs(host,query,scores={n:float(n) for n in host})
        self.assertTrue(guided['complete'])
        self.assertEqual(len(plain['matches']),35)
        self.assertEqual({frozenset(m['nodes']) for m in plain['matches']},{frozenset(m['nodes']) for m in guided['matches']})

    def test_learned_pool_cannot_claim_completeness(self):
        host=nx.complete_graph(7)
        result=search_subgraphs(host,nx.complete_graph(3),scores={n:float(n) for n in host},pool_size=4)
        self.assertFalse(result['complete'])
        self.assertTrue(result['search_exhausted'])
        self.assertEqual(result['stop_reason'],'candidate_pool')
        self.assertEqual(len(result['matches']),4)
        self.assertEqual(result['omitted_nodes'],3)

    def test_budget_termination_is_visible(self):
        result=search_subgraphs(nx.complete_graph(10),nx.complete_graph(4),max_states=12)
        self.assertFalse(result['complete'])
        self.assertEqual(result['stop_reason'],'state_limit')
        result=search_subgraphs(nx.complete_graph(10),nx.complete_graph(4),max_results=2)
        self.assertEqual(result['stop_reason'],'result_limit')
        self.assertFalse(result['complete'])

    def test_empty_host_and_one_node(self):
        self.assertTrue(search_subgraphs(nx.Graph(),nx.path_graph(3))['complete'])
        self.assertEqual(len(search_subgraphs(nx.path_graph(5),nx.empty_graph(1))['matches']),5)
        with self.assertRaises(ValueError):search_subgraphs(nx.path_graph(5),nx.Graph())

    def test_root_constraints_are_respected(self):
        host=nx.star_graph(4)
        query=nx.path_graph(3)
        result=search_subgraphs(host,query,fixed={1:0})
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['matches']),6)
        for m in result['matches']:self.assertEqual(m['mapping'][1],0)

    def test_rooted_ego_social_roles(self):
        host=nx.Graph([('A','B'),('A','C'),('B','C'),('A','D'),('D','E'),('D','F'),('E','F')])
        result=rooted_neighborhoods(host,'A')
        self.assertTrue(result['complete'])
        self.assertEqual({m['center'] for m in result['matches']},{'A','D'})

    def test_no_silent_exhaustive_candidate_limit(self):
        host=nx.path_graph(200)
        result=search_subgraphs(host,nx.path_graph(5),max_states=1000000)
        self.assertGreater(result['possible_node_sets'],60000)
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['matches']),196)

    def test_editor_api_serialization(self):
        params=dict(query_nodes='A B C D E',query_edges='A B\nB C\nC D\nD A\nC E\nD E',host_kind='planted',host_n=30)
        result=run_search(params)
        self.assertTrue(result['complete'])
        self.assertTrue(result['matches'])
        for m in result['matches']:
            self.assertEqual(len(m['mapping']),5)
            self.assertEqual(len(set(p['host'] for p in m['mapping'])),5)
        with self.assertRaises(ValueError):run_search(dict(params,query_nodes='A B C D E F G H I'))

    def test_gnn_ranking_is_used_and_pool_is_reported(self):
        class Ranker:
            def rank(self,host,query):return {n:float(n) for n in host}
        result=run_search(dict(query_nodes='a b c',query_edges='a b\nb c',host_kind='path',host_n=20,strategy='guided',pool_size=5),Ranker())
        self.assertEqual(result['omitted_nodes'],15)
        self.assertEqual(len(result['matches']),3)
        self.assertFalse(result['complete'])

    def test_ranking_network_trains_on_query_and_host(self):
        model=QueryRanker()
        host=Batch.from_data_list([graph_data(nx.path_graph(8))])
        query=Batch.from_data_list([graph_data(nx.path_graph(4))])
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(host,query),torch.tensor([1.,1.,1.,1.,0.,0.,0.,0.]))
        loss.backward()
        self.assertGreater(model.head[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.convs[0].nn[0].weight.grad.abs().sum().item(),0)

    def test_public_matcher_accepts_arbitrary_query(self):
        from src.subgraph_matcher import create_matcher
        matcher=create_matcher()
        matches=matcher.find_similar_subgraphs(nx.path_graph(9),nx.path_graph(5),top_k=100)
        self.assertEqual(len(matches),5)
        self.assertTrue(matcher.last_query_search['complete'])

    def test_fractional_edit_count_is_rejected(self):
        with self.assertRaises(ValueError):
            run_search(dict(query_nodes='A B',query_edges='A B',host_kind='path',max_edits=1.5))


    def test_ranker_checkpoint_and_relabeling(self):
        model,report=load_ranker()
        self.assertEqual(len({report['train_seed'],report['validation_seed'],report['test_seed']}),3)
        host=nx.path_graph(10)
        relabeled=nx.relabel_nodes(host,{n:f'N{n}' for n in host})
        first=model.rank(host,nx.path_graph(4))
        second=model.rank(relabeled,nx.path_graph(4))
        for n in host:self.assertAlmostEqual(first[n],second[f'N{n}'],places=5)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
