"""Regression coverage for failures that would invalidate routing experiments."""
import copy
import json
import pytest
from pathlib import Path
from rag_lab.evaluation.identity import row_fingerprint, RUBRIC_VERSION
from rag_lab.evaluation.four_way_report import report as four_way
from rag_lab.evaluation.router_report import report as router_report
from rag_lab.evaluation.experiment import bind, manifest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.routing.train_router import prepare_rows
from rag_lab.core.pipeline import EvidenceAwarePipeline
from rag_lab.core.trace import RAGResult
from rag_lab.core.outcomes import answered


def generation(strategy='naive', backend='dense', qid='q'):
    return dict(id=qid, strategy=strategy, backend=backend, question='Explain the source evidence.',
                answer='Supported claim', contexts=['Source evidence'],
                sources=[{'paper_id':'p','source':'p.pdf'}], source_documents=['p'],
                ground_truth='Verified reference explanation', model='mock',
                latency_ms=1000, trace={'gpt_requests':1}, generation_status='answered')


def judgment(row, quality=.8):
    return {**{k:row[k] for k in ('id','strategy','backend')},
            'judge_version':RUBRIC_VERSION,'input_fingerprint':row_fingerprint(row),
            'answer_correctness':quality,'faithfulness':quality,'answer_relevance':quality,
            'citation_support':quality}


def dataset():
    row=generation()
    return {'metadata':{'papers':[{'short_id':'p','file':'p.pdf'}]},
            'questions':[{k:row[k] for k in ('id','question','ground_truth','source_documents')}]}


def test_training_rejects_stale_versions_fingerprints_duplicates_and_missing_cost():
    rows=[generation(),generation('crag')]
    scores=[judgment(r) for r in rows]
    assert len(prepare_rows(rows,scores))==1
    for field,value in [('judge_version','obsolete'),('input_fingerprint','stale')]:
        bad=copy.deepcopy(scores);bad[0][field]=value
        assert prepare_rows(rows,bad)==[]
    with pytest.raises(ValueError,match='Duplicate training'):
        prepare_rows(rows+[rows[0]],scores)
    with pytest.raises(ValueError,match='Duplicate judge'):
        prepare_rows(rows,scores+[scores[0]])
    rows[0]['trace']={}
    assert prepare_rows(rows,scores)==[]


def test_training_uses_measured_cost_not_strategy_guess():
    rows=[generation(),generation('crag')]
    rows[0]['trace']['gpt_requests']=5
    assert prepare_rows(rows,[judgment(r) for r in rows])[0][2]=='crag'


def test_four_way_rejects_duplicates_and_entirely_missing_questions(tmp_path):
    data=dataset(); dataset_path=tmp_path/'eval.json';dataset_path.write_text(json.dumps(data))
    rows=[generation(s,b) for s in ('naive','crag') for b in ('dense','colbert')]
    gen=tmp_path/'gen.jsonl'; scores=tmp_path/'scores.jsonl'
    scores.write_text(''.join(json.dumps(judgment(r))+'\n' for r in rows))
    gen.write_text(''.join(json.dumps(r)+'\n' for r in rows+[rows[0]]))
    with pytest.raises(ValueError,match='Duplicate generation'):
        four_way(gen,scores,dataset_path,tmp_path/'out.json',require_complete=True)
    gen.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    data['questions'].append({**data['questions'][0],'id':'missing'})
    dataset_path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Expected/observed'):
        four_way(gen,scores,dataset_path,tmp_path/'out.json',require_complete=True)
    assert four_way(gen,scores,dataset_path,tmp_path/'subset.json',require_complete=True,
                    expected_ids=['q'])['all_four_arms_count']==1


def test_empty_report_and_malformed_checkpoint_fail(tmp_path):
    p=tmp_path/'empty.json';p.write_text(json.dumps({'metadata':{'papers':[]},'questions':[]}))
    with pytest.raises(ValueError,match='nonempty'):
        four_way(tmp_path/'absent',tmp_path/'scores',p,tmp_path/'out',require_complete=True)
    p.write_text('{"id":"ok"}\n{"id":')
    with pytest.raises(ValueError,match=':2'):
        read_jsonl(p)


def test_verification_is_an_abstention_with_full_call_token_latency_accounting(monkeypatch):
    class Strategy:
        def run_with_trace(self,q):
            return RAGResult(q,'Unsupported','naive',['evidence'],[{'id':'p'}],1,
                             {'gpt_requests':1,'usage':{'total_tokens':10}})
    class Verify:
        calls=0
        def generate(self,*args,**kwargs):
            self.calls+=1
            return '{"supported":false}',{'total_tokens':7}
    import rag_lab.core.pipeline as module
    times=iter([0.0,2.0]);monkeypatch.setattr(module.time,'perf_counter',lambda:next(times))
    result=EvidenceAwarePipeline(Strategy(),verify_on_warning=True,verifier=Verify()).run_with_trace('q')
    assert result.generation_status=='abstained'
    assert not answered(result.to_dict())
    assert result.trace['gpt_requests']==2
    assert result.trace['usage']['total_tokens']==17
    assert result.latency_ms==2000


def test_manifest_rejects_model_dataset_and_index_changes(tmp_path):
    folder=tmp_path/'data/chroma_naive_gemini';folder.mkdir(parents=True)
    (folder/'vectors.bin').write_bytes(b'one')
    config={'backends':['dense'],'strategies':['naive'],'model':'m1'}
    original=manifest(tmp_path,dataset(),config)
    output=tmp_path/'runs.jsonl'
    bind(output,original)
    assert bind(output,manifest(tmp_path,dataset(),config))==original['experiment_id']
    for value in [manifest(tmp_path,dataset(),{**config,'model':'m2'}),
                  manifest(tmp_path,{'questions':[]},config)]:
        with pytest.raises(ValueError,match='manifest mismatch'):
            bind(output,value)
    (folder/'vectors.bin').write_bytes(b'two')
    with pytest.raises(ValueError,match='manifest mismatch'):
        bind(output,manifest(tmp_path,dataset(),config))
    legacy=tmp_path/'legacy.jsonl';legacy.write_text('{}\n')
    with pytest.raises(ValueError,match='Legacy output'):
        bind(legacy,original)


def test_router_report_measures_paired_utility_and_rejects_stale_scores():
    rows=[generation(),generation('heuristic_controller')]
    rows[1]['trace']['gpt_requests']=2
    scores=[judgment(r) for r in rows]
    result=router_report(rows,scores,dataset(),baseline_arms=['dense:naive'],
                         router_arm='dense:heuristic_controller')
    compare=result['router_comparisons']['dense:naive']
    assert compare['mean_utility_delta']==pytest.approx(-.025)
    assert compare['paired_bootstrap_95_interval']==pytest.approx([-.025,-.025])
    scores[1]['input_fingerprint']='stale'
    with pytest.raises(ValueError,match='Missing matching judge'):
        router_report(rows,scores,dataset(),baseline_arms=['dense:naive'],router_arm='dense:heuristic_controller')


def test_pipeline_factory_provenance_and_adaptive_abstention_resumption(tmp_path,monkeypatch):
    from rag_lab.evaluation import generate
    from rag_lab.llms.gpt_adapter import build_chat_model
    from rag_lab.core.factory import build_pipeline
    from rag_lab.knowledge.paper_registry import PaperRegistry
    from langchain_core.documents import Document
    class Store:
        def as_retriever(self,search_kwargs=None):
            return self
        def invoke(self,q,**kwargs):
            return [Document(page_content='XPINN evidence.',metadata={'source':'xpinn.pdf','page':0})]
    class Transport:
        calls=0
        def generate(self,*args,**kwargs):
            self.calls+=1
            return 'Answer',{}
    transport=Transport();llm=build_chat_model(model='mock',transport=transport)
    registry=PaperRegistry([{'short_id':'xpinn','file':'xpinn.pdf'}])
    direct=build_pipeline('naive',Store(),llm,registry).run_with_trace('Explain XPINN')
    assert direct.sources[0]['paper_id']=='xpinn'
    assert direct.sources[0]['id'].startswith('xpinn:')
    (tmp_path/'eval').mkdir()
    (tmp_path/'eval/eval_set.json').write_text(json.dumps({'metadata':{'papers':registry.papers},
        'questions':[{'id':str(i),'question':'Compare all three papers in this batch.'} for i in range(2)]}))
    monkeypatch.setattr(generate,'create_backend',lambda *a,**k:Store())
    monkeypatch.setattr(generate,'build_chat_model',lambda **k:llm)
    output=tmp_path/'gen.jsonl'
    assert generate.generate(tmp_path,output,['heuristic_controller'],['dense'],model='mock')==2
    assert all(r['generation_status']=='abstained' for r in read_jsonl(output))
    assert generate.generate(tmp_path,output,['heuristic_controller'],['dense'],model='mock')==0
    assert transport.calls==1  # only the direct factory smoke answer


def test_training_saves_utility_split_and_loadable_artifact(tmp_path):
    from rag_lab.routing.train_router import train
    from rag_lab.routing.adaptive_router import AdaptiveRouter
    generations=[];scores=[]
    for i in range(32):
        for name in ('naive','hyde'):
            row=generation(name,qid=str(i))
            row['question']=f'Compare the methods for equation {i}?' if i%2 else f'What is parameter {i}?'
            generations.append(row)
            winner='hyde' if i%2 else 'naive'
            scores.append(judgment(row,.95 if name==winner else .4))
    path=tmp_path/'router.joblib'
    result=train(generations,scores,path)
    assert not set(result['train_ids']) & set(result['test_ids'])
    assert 'mean_regret' in result['utility_holdout']
    router=AdaptiveRouter({'naive':object(),'hyde':object()},path,backend='dense')
    assert router.choose('Compare the methods?') in ('naive','hyde')
    with pytest.raises(ValueError,match='backend'):
        AdaptiveRouter({'naive':object(),'hyde':object()},path,backend='colbert')


def test_frozen_evaluation_hash_is_checked_before_model_construction(tmp_path,monkeypatch):
    from rag_lab.evaluation import generate
    (tmp_path/'eval').mkdir()
    (tmp_path/'eval/eval_set.json').write_text(json.dumps(dataset()))
    freeze=tmp_path/'freeze.json'
    freeze.write_text(json.dumps({'schema':'frozen-evaluation-v1','review_declaration':True,'canonical_sha256':'stale'}))
    monkeypatch.setattr(generate,'build_chat_model',lambda **k:pytest.fail('Constructed model before freeze validation'))
    with pytest.raises(ValueError,match='Frozen evaluation'):
        generate.generate(tmp_path,tmp_path/'out',['naive'],['dense'],frozen_eval=freeze)


def test_report_rejects_changed_corpus_identity():
    rows=[generation(),generation('heuristic_controller')]
    rows[0]['index_fingerprints']={'dense':'first'}
    rows[1]['index_fingerprints']={'dense':'second'}
    with pytest.raises(ValueError,match='Index identity'):
        router_report(rows,[judgment(r) for r in rows],dataset(),baseline_arms=['dense:naive'],
                      router_arm='dense:heuristic_controller')
