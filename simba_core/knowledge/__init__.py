"""Local, namespaced knowledge storage and lexical retrieval."""

from simba_core.knowledge.evaluation import evaluate_retrieval
from simba_core.knowledge.store import KnowledgeStore

__all__ = ["KnowledgeStore", "evaluate_retrieval"]
