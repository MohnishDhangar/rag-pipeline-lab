"""Local Streamlit demo; never deploy with a shared user's OAuth credential.

Start: rag-lab dashboard
"""
import logging
import os
import pandas as pd
import streamlit as st

from rag_lab.evaluation.benchmark import read_jsonl

st.set_page_config(page_title="RAG Pipeline Lab",layout="wide")
st.title("RAG Pipeline Lab")
st.caption("Adaptive scientific retrieval, source evidence, and controlled evaluation")

tab_live,tab_results,tab_sources=st.tabs(["Ask research questions","Benchmark explorer","Evidence graph"])

with tab_live:
    from rag_lab.cli import artifact_root, load_registry
    from rag_lab.core.settings import index_locations
    from rag_lab.llms.factory import PROVIDERS, resolve_model, resolve_provider

    st.write("Uses locally configured inference credentials.")
    configured = os.getenv("RAG_LLM_PROVIDER") or "chatgpt_oauth"
    selected_provider = st.selectbox("Inference provider", PROVIDERS,
                                     index=PROVIDERS.index(configured) if configured in PROVIDERS else 0)
    selected_model = st.text_input("Model identifier (blank uses provider environment/default)")
    q=st.text_area("Scientific question",placeholder="Compare PINNs and MeshGraphNets...")
    from rag_lab.core.factory import STRATEGIES
    strategy=st.selectbox("Strategy",STRATEGIES)
    controller=strategy in ('dense_mmr','heuristic_controller')
    backends = ['colbert'] if strategy == 'comparison_evidence' else (['dense'] if controller else ['dense','colbert'])
    backend=st.selectbox("Retrieval backend",backends)
    grader_budget=st.slider("Controller grading budget",0,2,1)
    use_graph=st.checkbox("Augment retrieval with scientific evidence graph",value=False,disabled=controller or strategy == 'comparison_evidence')
    if controller or strategy == 'comparison_evidence':
        use_graph=False
    root = artifact_root(None)
    if strategy=='learned_router' and not (root / 'data/adaptive_router.joblib').exists():
        st.caption('No trained router is installed. This selection currently uses naive retrieval.')
    verify_flag=st.checkbox("Verify answers with uncertain evidence (extra inference)",value=False)
    if st.button("Generate answer",disabled=not q.strip()):
        try:
            from rag_lab.core.factory import create_backend, build_pipeline
            from rag_lab.llms.factory import build_chat_model
            provider = resolve_provider(selected_provider)
            model = resolve_model(provider, selected_model or None)
            registry = load_registry(root)
            indexes = index_locations(root)
            cache_key = (root, backend, indexes, os.getenv('RAG_CHROMA_COLLECTION'))
            cached = st.session_state.get('retrieval_store')
            if cached is None or cached[0] != cache_key:
                cached = (cache_key, create_backend(backend, root))
                st.session_state['retrieval_store'] = cached
            path=root / 'data/adaptive_router.joblib'
            pipeline=build_pipeline(
                strategy,cached[1],build_chat_model(provider=provider,model=model),registry,
                root=root,backend=backend,graph_path=root / 'data/evidence_graph.json' if use_graph else None,
                verify_on_warning=verify_flag,controller_grader_budget=grader_budget,
                router_model=path if strategy=="learned_router" and path.exists() else None)
            result=pipeline.run_with_trace(q)
            st.session_state['current_result'] = {**result.to_dict(), 'provider': provider, 'model': model}
        except Exception as exc:
            logging.getLogger(__name__).warning('Dashboard request failed (%s)', type(exc).__name__)
            st.session_state.pop('current_result', None)
            st.error('Could not answer. Check the configured provider, model, and local artifacts.')
    result=st.session_state.get("current_result")
    if result:
        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"{result['provider']} · {result['model']}")
        st.caption("Selected strategy: "+str(result.get("trace",{}).get("selected_route",result["strategy"])))
        st.write("Latency (ms):",result["latency_ms"])
        st.write("Outcome:",result.get('generation_status','historical'))
        st.write("Reliability:",result.get("trace",{}).get("reliability"))
        with st.expander("Retrieved source evidence"):
            for src,context in zip(result["sources"],result["contexts"]):
                st.write(src)
                st.text(context[:2200])

with tab_results:
    p=root / 'eval'
    files=sorted(p.glob("*.jsonl")) if p.exists() else []
    result_file=st.selectbox("Saved evaluation file",files,format_func=str) if files else None
    if result_file:
        rows=read_jsonl(result_file)
        if rows:
            frame=pd.DataFrame(rows)
            numeric=[k for k in ("faithfulness","answer_correctness","answer_relevance",
                                  "citation_support","precision_at_k","recall_at_k","mrr_at_k","ndcg_at_k")
                     if k in frame.columns]
            dimensions=[k for k in ("strategy","backend") if k in frame.columns]
            st.dataframe(frame, use_container_width=True)
            if numeric and dimensions:
                st.subheader("Mean benchmark metrics")
                means=frame.groupby(dimensions,dropna=False)[numeric].mean(numeric_only=True)
                st.dataframe(means.round(3),use_container_width=True)
                st.bar_chart(means)
            else:
                st.info("These are generation traces; use the offline evaluators for quality scores.")
        else: st.info("No rows found.")
    else: st.info("No local JSONL runs found. Use the generation and evaluation CLI.")

with tab_sources:
    graph_path=root / 'data/evidence_graph.json'
    if not graph_path.exists():
        st.info("Build the graph first with: python -m rag_lab.knowledge.build_graph")
    else:
        from rag_lab.knowledge.evidence_graph import EvidenceGraph
        graph=EvidenceGraph.load(graph_path)
        st.metric("Indexed evidence passages",len(graph.nodes))
        st.metric("Scientific papers",len(graph.papers))
        query=st.text_input("Explore concept connections")
        if query:
            for evidence in graph.query(query):
                st.markdown("**"+str(evidence.paper_id)+" · page "+str(evidence.page)+"**")
                st.write(evidence.text[:1400])
