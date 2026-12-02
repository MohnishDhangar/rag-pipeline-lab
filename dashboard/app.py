"""Source checkout entry point for the optional RAG Lab dashboard."""
from runpy import run_module

run_module('rag_lab.application.dashboard', run_name='__main__')
