"""Single-pass synthesis over the evidence selected by bounded retrieval."""
from hashlib import sha256
from pathlib import Path
from threading import RLock

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_lab.core.trace import TraceableStrategy
from rag_lab.retrieval.bounded_repair import BoundedEvidenceRetriever

TOKENIZER_PATH = Path('data/models/bge-small-en-v1.5/tokenizer.json')


class SelectedEvidenceStrategy(TraceableStrategy):
    @staticmethod
    def quotation_view(result, fields):
        """Reconstruct the exact evidence seen by synthesis before adding a schema."""
        from rag_lab.knowledge.citations import citation_label
        context = '\n\n'.join(f'[SOURCE {citation_label(p.label())}]\n{p.text}' for p in result.passages)
        if (context != result.context or sha256(context.encode()).hexdigest() != result.trace['context_sha256']
                or [p.id for p in result.passages] != result.trace['context_ids']):
            raise ValueError('Selection differs from the verified context')
        return dict(question=result.request.question, requested_fields=fields, context=context)

    def __init__(self, retriever, llm, trace_key):
        self.llm = llm
        self.retriever = retriever
        self.trace_key = trace_key
        # Keep the original-context trace bound to its own request on a reused pipeline.
        self._request_lock = RLock()
        self.prompt = ChatPromptTemplate.from_template(
            'Answer only from the context. Cite supporting passages using their exact [SOURCE ...] '
            'labels and never invent citations. Context:\n{context}\n\nQuestion: {question}'
        )

    def retrieve(self, question):
        with self._request_lock:
            return self.retriever.retrieve(question).documents

    def run(self, question):
        with self._request_lock:
            return self._answer(question)

    def _answer(self, question):
        request = getattr(self, '_resolved', None)
        options = {'request': request} if request else {}
        selected = self.retriever.retrieve(question, **options)
        self.last_contexts = selected.documents
        self.selection_trace = {
            **selected.trace,
            'prompt_context_sha256': sha256(selected.prompt_context.encode()).hexdigest(),
        }
        if not self.last_contexts or (request and request.missing(d.metadata.get('paper_id')
                                                                for d in self.last_contexts)):
            return 'Insufficient retrieved evidence to answer this question.'
        return (self.prompt | self.llm | StrOutputParser()).invoke({
            'context': selected.prompt_context, 'question': question,
        })

    def run_with_trace(self, question):
        with self._request_lock:
            result = super().run_with_trace(question)
            result.trace[self.trace_key] = self.selection_trace
            return result

    def run_with_request(self, request):
        with self._request_lock:
            self._resolved = request
            try:
                return self.run_with_trace(request.question)
            finally:
                self._resolved = None


class BoundedRepairStrategy(SelectedEvidenceStrategy):
    def __init__(self, store, llm, registry, count_tokens):
        super().__init__(BoundedEvidenceRetriever(store, registry, count_tokens), llm, 'bounded_repair')
