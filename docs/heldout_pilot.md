# Frozen question-answer and routing pilot

The project owner approved the 12 question-answer pairs on 2026-10-26. The exact
statement, candidate hash and source-corpus hash are recorded in
`eval/review/new_papers/qa_approval.json`. The questions and references were
copied unchanged into `eval/new_papers_reviewed.json`; the original candidate
remains preserved. Evidence quotations, page locations and source hashes passed
automated validation. An independent full-PDF audit is not asserted.

The reviewed dataset was frozen before inference in
`eval/new_papers_reviewed.freeze.json`, canonical SHA-256
`fe1e0b08ed2bc9d52ff44caf0b06e26f6df6caf466eb788f693d63a0de75e8e6`.
It contains ten single-paper and two cross-paper questions. Their source papers
are disjoint from the 63-question development set.

## Protocol

`docs/heldout_pilot_protocol.json` was saved before generation. It specifies
four fixed baselines (dense/ColBERT × naive/CRAG), plus the actual heuristic
controller, all using `gpt-6-sol`. Embeddings remain local. CPU work is limited
to two threads. Response caching and optional answer verification are disabled.
CRAG can use two evidence grades; the controller can use one. Generation and
judging use the project's existing OAuth connection.

Primary utility is judged answer correctness minus 0.025 times measured GPT
calls. Abstentions contribute zero correctness and retain their incurred call
costs. Report latency separately. Saved generations bind corpus/index identities,
question set, source registry, model, settings, code and dependency versions.
Judgments bind the exact generation fingerprints.

`docs/heldout_pilot_status.json` records execution status. Completed baseline
rows are in `eval/heldout_local_fixed_v1.jsonl`. The controller uses
`eval/heldout_local_controller_v1.jsonl`. No prompts, references, routing rules
or confidence thresholds are tuned on the results of this pilot.

## Interpretation limits

This is a small descriptive pilot, with one execution per question and arm.
Scores are model judgments, not independent scientific truth; the judge and
generator use the same model. Different answers on the same selected route can
reflect generation variability. Question-level bootstrap intervals do not
account for the clustering of questions within five source papers. Selecting
the best fixed arm and the per-question oracle on this sample is hindsight
analysis, not an independently validated deployment choice.

Provider interruptions are recorded separately in
`eval/heldout_operational_events.jsonl`. Per-completed-execution latency and
request counts exclude interrupted attempts; overall wall time and provider
usage can therefore be higher. No completed answer is discarded on retry.

The learned router still requires a fresh set of matched development executions
on the current corpus. Do not train it on this frozen 12-question pilot.
