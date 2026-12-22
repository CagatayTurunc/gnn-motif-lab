"""GNN Motif Lab: exact references and a separately trained GIN classifier."""
__version__ = '3.0.0'
__all__ = ['SubgraphGNN', 'MotifGNN', 'QueryRanker', 'SubgraphMatcher', 'visualize_matches', 'visualize_graph']

def __getattr__(name):
    if name == 'QueryRanker':
        from .query_model import QueryRanker
        return QueryRanker
    if name in ('SubgraphGNN', 'MotifGNN'):
        from . import model
        return getattr(model, name)
    if name == 'SubgraphMatcher':
        from .subgraph_matcher import SubgraphMatcher
        return SubgraphMatcher
    if name in ('visualize_matches', 'visualize_graph'):
        from . import visualize
        return getattr(visualize, name)
    raise AttributeError(name)
