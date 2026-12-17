# Branch reconciliation — 2026-12-02

Base architecture: checkpoint `193e331`. Integrated feature tip `a80182c`, common ancestor `bfe9fda`. Both parents are retained.

- The checkpoint's Cloud provider, package factory, strict JSONL reader, manifest-bound generation, Batch importer, fingerprint functions, and historical evaluation data are preserved.
- Feature-only notebook changes and two historical milestone documents are included.
- Restore provider-aware optional structured verification, transport inference from direct strategy instances, legacy judge provider identity checking, and dashboard provider/model selection, retaining the shared factory and environment defaults.
- Restore feature ignore rules for newly generated provider outputs; existing tracked results are unchanged.
- Retain deliberate RAPTOR retirement rather than restoring its modified legacy notebook.
- Feature CRAG v6, provider adapters, paired reports and regression tests were already present or superseded in the checkpoint.
- No change to the scientific judge rubric, generation fingerprint, frozen data, or Batch request identity. Historical runs remain tied to their original source and cannot be represented as new-code runs.
- The draft requires offline CI on Python 3.11 and 3.14; no Cloud inference or credit usage is authorized by this merge.
