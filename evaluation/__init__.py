"""Offline, judge-free answer metrics for stored lsrag result files.

These scores (exact match, token F1, ROUGE-L) do not call a model. The Ragas
judge and the embedding nDCG in ``backend/src/modules/metrics/rag_metrics.py``
are a separate path and are left unchanged.
"""
