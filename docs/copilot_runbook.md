# Private passage search · operator runbook

**Local, offline use only.** The application defaults to BM25. The demo uses invented papers and a tiny tokenizer. Shared access, live model evaluation and interactive Cloud processing have separate approval gates. No command in this runbook invokes an external model. Keep the benchmark area, staged bundles and reviews outside the web root and out of source control.

## Start the offline demo

Use Linux x86-64 or aarch64 with Landlock ABI 4 or later, libseccomp, SQLite FTS5, Poppler tools in `/usr/bin`, and Python 3.11 or newer with the `search` extra. From a provisioned checkout, `rag-venv/bin/python -m rag_lab.cli demo` creates a temporary store, serves it on loopback and discards it on exit. An installed wheel provides `rag-lab demo`. Use `--port` to change the local port.

To inspect each step and keep the synthetic store, run the following in Bash. A new root prevents overwriting prior runs.

```bash
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONPATH=. PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=true
export ANONYMIZED_TELEMETRY=False OTEL_SDK_DISABLED=true
mkdir -p data/benchmarks
RUN=$(mktemp -d data/benchmarks/copilot-local-XXXXXXXX)
PY=rag-venv/bin/python
"$PY" -m rag_lab.cli fixture --store "$RUN/demo"
"$PY" -m rag_lab.cli doctor --backend bm25 --artifact-root "$RUN/demo/versions/demo-1"
"$PY" -m rag_lab.cli search --store "$RUN/demo" \
  'Compare sampling points and boundary conditions in Alder and Birch.'
"$PY" -m rag_lab.cli serve --fixture --store "$RUN/demo" --port 8877
```

Open [the local demo](http://127.0.0.1:8877). Ada sees three papers. Ben sees Birch only. Follow a page link and compare the highlight with the PDF. Uncheck a paper or reset the selection before changing scope. As Ada, reset the selection and ask “What boundary conditions were used in the Cedar cavity experiment?” The table shows **No clear match** above a related passage. A gap describes the search result and does not establish that the paper omits a fact. Stop with Ctrl+C. The demo refuses non-loopback peers, forwarded requests and non-demo editions. Never proxy this listener in fixture mode. Regenerate a fresh synthetic store after changing fixture text. A saved demo from another edition will fail the startup check.

Use the same Python commands with `rag-lab` in place of `"$PY" -m rag_lab.cli` after installing a wheel. No model credentials, Chroma service or downloaded neural weights are needed for lexical search.

## Stage a reviewed private collection

An operator supplies a reviewed registry at `$SOURCE/config/papers.json`, the matching corpus at `$SOURCE/data/corpus.jsonl`, an approved PDF directory and the pinned local BGE tokenizer. Keep original editions. Each row needs passage text and metadata with stable source, ID, paper, SHA-256, one-based PDF page number, zero-based page index and reversible character offsets. The [fixture writer](../rag_lab/copilot/fixture.py) shows the schema. A curator must verify rights to store, search, render and separately process each edition externally, including any limits on derived indexes and weights.

```bash
STORE="$RUN/private"
TOKENIZER=data/models/bge-small-en-v1.5/tokenizer.json
"$PY" -m rag_lab.cli stage --store "$STORE" --version v1 --source "$SOURCE" \
  --papers "$PDF_DIR" --tokenizer "$TOKENIZER"
"$PY" -m rag_lab.cli doctor --backend bm25 --artifact-root "$STORE/versions/v1"
"$PY" -m rag_lab.cli activate --store "$STORE" --version v1
"$PY" -m rag_lab.cli search --store "$STORE" --paper "$PAPER_ID" 'What was measured?'
```

Repeat `--papers` for multiple directories or `--paper` for up to six required papers. To add the independently verified ColBERT capability, pass `--colbert-index-sha256 "$PIN"` to stage a new version alongside the lexical index. This requires the original PLAID directory, manifest and both mappings under `$SOURCE/data`. Supply the independently recorded snapshot, never a digest computed from an untrusted upload. Use the provisioned PyLate interpreter and offline pinned weights for `search --backend colbert`. The optional `comparison` backend changes multi-paper packing only. Missing weights, bad bindings and unavailable backends fail explicitly.

Staging treats PDFs as untrusted. The worker uses a read-only allowlist, syscall restrictions, 768 MiB address space, 10 CPU seconds, 8 MiB output and a 15-second wall limit per Poppler operation. Each PDF must fit 64 MiB, 500 physical pages and a 120-second extraction deadline. Inspect failed builds privately. An incomplete `.building-*` tree is ineligible for activation. Never relax the worker to bypass an extraction failure. Inspect the original page, fix the input under a new version and retain the old manifest.

## Explore a verified collection locally

Use a private terminal on the operator's machine. This session has access to all papers in the chosen store. It opens no listener and does no generation. The terminal and scrollback will contain private text. A changed active collection requires restarting the session.

```bash
"$PY" -m rag_lab.cli explore --store "$STORE"
```

Start with `/papers`, or filter titles and IDs with `/papers graph`. Select one to six IDs with `/use ID ID` or name the papers in a question. Read the current selection in the prompt. Ask a follow-up, open an excerpt with `/show 1`, save the displayed sources with `/save my-search.json`, clear scope with `/reset` and exit with `/quit`. The terminal filters control characters. A save creates a new owner-only file and refuses to overwrite an existing one. There is no automatic transcript.

Choose a mode with `--backend` in `explore`, `reader` or `search`. The authenticated service uses the same names in the `backend` setting. Keep `bm25` as the default.

Search uses the CPU of the machine that holds the index. In the local reader that is your computer. None of these modes sends a query to an LLM or accepts an API key for retrieval. Provider settings for generation and judging belong to separate workflows and do not accelerate search. The `search` installation does not require OAuth. The `oauth` and `rag` extras retain signed token verification for separate provider use.

| Mode | Required local artifacts | How it presents evidence |
| --- | --- | --- |
| `bm25` | Lexical bundle | Standard lexical search |
| `bm25-windows` | Lexical bundle | Wider excerpts on one physical page |
| `colbert`, `comparison`, `adjacent`, `sections` | Verified neural bundle, PyLate and pinned weights | Earlier short-passage modes for comparison and local use |
| `windows` | Same neural artifacts | Fixed page windows with structure-aware selection |
| `focused` | Same neural artifacts | Experimental search for statements about the requested method, conditions or measurement |
| `evidence` | Same neural artifacts | Experimental sentence matching for experimental conditions and method details, with a separate clause for each unambiguously named study |

For local neural search, point `NEURAL` to the provisioned interpreter and `STORE` to a verified collection.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$NEURAL" -m rag_lab.cli explore --backend focused --store "$STORE"
```

On the checkout with the December 14 literature collection, open `data/literature/2026-12-14/index.html` locally. From the repository root run `./data/literature/2026-12-14/explore` or `./data/literature/2026-12-14/explore focused`. These commands open the private 55-paper research collection. The 20 editions reserved for review stay separate. PDFs and indexes are excluded from the distribution.

For a comparison, select the papers explicitly and start with one property. Check each paper and its physical page. If an expected detail is missing, try the authors’ terms or ask a narrower follow-up. Wording can change the results. The JSON `search` command includes `reading` for reader cues and retains `cells` for compatibility. A legacy `located` field can appear even when a required fact is missing. See the [current study](copilot_focus_report.md) and [shorter-passage comparison](copilot_sections_report.md).

## Local browser reader

Use a private terminal and a private browser window on the same trusted computer. This single-operator command grants access to **every edition in the selected store**. Use it only for a local collection you are permitted to read in full. Keep it off shared workstations and forwarded ports. Group access remains subject to the separate HTTPS service and release criteria.

```bash
./data/literature/2026-12-14/reader evidence
```

The launcher is specific to the provisioned checkout. It selects the 55-paper research store, sets the offline flags and uses the local PyLate environment for neural modes. Omit the mode for BM25. For terminal-only neural search use `./data/literature/2026-12-14/reader evidence --terminal`. A packaged installation with the search dependencies supports `rag-lab reader --store "$STORE"` on a verified non-demo store. Neural modes additionally require the pinned weights and ColBERT dependencies.

1. Wait for verification and index loading. Open the printed `http://127.0.0.1` address including its port. Enter user `reader` and the generated password. Decline password saving. The password appears only on the terminal and must remain private.
2. Filter by author, title or paper ID. Check up to six papers. The chips above the results control the **next** question. Press Search or Ctrl+Enter. If a title is ambiguous, select it and resubmit with **Edit question**.
3. Read **Where to look**. Each excerpt is verbatim. **Related wording** is a topical lead. **Quantity nearby** identifies a directly attached literal. **Check context** calls attention to qualifiers, negation, multiple values or a possible mismatch. **No clear match** means no eligible sentence was found within these passages. It says nothing about the rest of the paper. Always check the units, sign, setting and comparison group.
4. Follow **In context** to the displayed passage or a numbered page link to the full physical page and highlighted transcript. Check tables, equations and hyphenation against the original PDF. Save the record under **How this result was assembled** if you want to revisit it.
5. Choose **End session**, close the private window and stop the process with Ctrl+C. A session expires after 30 minutes. Restart for a fresh password or after an edition switch. The reader uses one in-memory history for this operator, has no browser session cookie, and offers no generation or feedback submission. The password is scoped to this address and port. Do not share the terminal or password.

### Recheck a source record

A record contains private question text, displayed passages, physical pages, full PDF digests, transcript offsets and highlights. Keep downloads in a private directory. Browser downloads follow the browser’s file permission settings. Position zero is the first character of an extracted physical page. The end offset is exclusive.

```bash
./data/literature/2026-12-14/reader verify "$HOME/Downloads/sources.json"
# For an installed CLI and your own active collection
rag-lab verify-record --store "$STORE" --record my-search.json
```

Verification uses the active bundle and local source bytes, with no neural inference. It checks the file checksum, source identities, exact page slices, highlights and serialized context. A changed version or excerpt fails verification. The record is unsigned. Verification cannot establish who wrote the question, which ranking ran, whether the highlighted statements are sufficient or whether a scientific claim is true.

### Compact local search and personal embeddings

`terms` is the lexical control for the compact experiment. `compact` combines
lexical retrieval and CPU BGE embeddings. Both use page windows from the active
verified bundle. To use compact, install the `search` and `local_dense` extras in
the same environment and provision the pinned BGE model directory locally.
The index and any provenance records contain private collection data.

```bash
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# MODEL points to the local pinned BGE snapshot. VECTORS is a new directory.
rag-lab prepare-vectors --store "$STORE" --model-dir "$MODEL" --output "$VECTORS"
# Record the identity printed by prepare-vectors as INDEX_ID.
rag-lab explore --store "$STORE" --backend compact --model-dir "$MODEL" \
  --vector-index "$VECTORS" --index-id "$INDEX_ID"
rag-lab reader --store "$STORE" --backend compact --model-dir "$MODEL" \
  --vector-index "$VECTORS" --index-id "$INDEX_ID"
rag-lab explore --store "$STORE" --backend terms
```

Preparation uses the local model and binds its vectors to the active collection.
Use the saved identity when opening the index. If the collection changes, prepare
a new index. Compact is experimental. Keep BM25 as the local default.

`personal` is a separate opt-in terminal command using the `personal` extra
and an already prepared index. It requires a service that offers the pinned
BGE model with compatible tokenizer, pooling and normalized vectors. A chat API
key alone does not provide that compatibility. Use a provider endpoint you
are authorized to use for the exact question text shown at confirmation.

```bash
rag-lab personal --store "$STORE" --vector-index "$VECTORS" \
  --index-id "$INDEX_ID" --endpoint "$EMBEDDING_URL"
```

Set `EMBEDDING_URL` to its HTTPS `/v1/embeddings` URL without a key. The
terminal displays the exact request body, including two public model probes and
up to two query strings. Each POST requires typing `SEND`. Use your own key at
the masked prompt. The provider can charge or retain the submitted text. Papers,
stored document vectors and source records stay local. An invalid response or
uncertain send ends that search without an automatic resend. Compatibility and
the confirmation flow were exercised with a simulated provider.

## Access and staging

Use [the v1 deployment files](../deploy/copilot/v1/). The example policy contains deliberately invalid digest placeholders. Keep live policy outside the versions directory in a regular file owned by the service user with mode 0600. The same restrictions apply to feedback. Permit only independently checked bundle identities and exact authorized edition digests. Read these from a verified manifest. A private token must be unique, random and at least 40 characters. Provision it through the group's secure channel. Compute the lowercase SHA-256 of its UTF-8 bytes without a trailing newline, for example with `python -c 'import getpass, hashlib; print(hashlib.sha256(getpass.getpass().encode()).hexdigest())'`. Keep only that digest in the policy. Do not put raw tokens on a command line or in a log.

Keep `cloud_editions` empty, `generation` and `judging` false. The serving process has no judge route and no automatic answer transport. The service reads the access policy and current bundle during each request. Publish changes with a same-directory atomic replacement. Removing a user or changing their token invalidates the session. Changes to editions, collection, backend or generation invalidate previous turns, links and selection. An expired session needs a new login. A single process owns session state, limited to 128 active sessions and 12 recent turns per session. There is no shared answer cache.

After independent release approval, run a single private listener behind a TLS proxy preserving the configured Host and Origin. Forward only private traffic. Enforce group identity, rate limits, small request bodies, connection timeouts and log redaction at the proxy. Do not expose the shell, operator CLI, dashboard, file system or a general PDF server. The service binds only to loopback. Use a trusted proxy on the same host or in the same network namespace.

```bash
rag-lab serve --store /srv/rag-lab/store --settings /etc/rag-lab/access.json --port 8877
curl --fail --silent http://127.0.0.1:8877/health
curl --fail --silent -H 'Host: search.example.invalid' http://127.0.0.1:8877/ready
```

Replace the example Host with the configured origin authority. Health reports process liveness only. Readiness verifies the current grants, all hashes, index membership and bundle identity again. Use it after deployment, after changes and periodically with a generous timeout for large collections. Do not send traffic on 503. A missing or mismatched entitlement must never be resolved by granting the whole collection.

The sample service unit assumes an installed wheel under `/opt/rag-lab/0.3.0rc3`, an unprivileged `rag-search` user, a read-only store and an existing writable `feedback.jsonl` owned by that user. The curator and serving user are separate roles. Grant read access through a protected read-only deployment mount or a deliberate ownership transfer of a verified staging copy. Keep the current pointer and policy directories mounted so atomic file replacements remain visible. Pre-create the feedback file in a new store with `install -m 600 /dev/null "$STORE/feedback.jsonl"` only if it does not already exist.

For the OCI recipe, prepare a new build directory containing only `Containerfile`, `.dockerignore`, an approved `requirements.lock` with exact hashes for every wheel including `rag_lab[search]==0.3.0rc3`, and those vetted wheels under `wheelhouse/`. The base image must be locally available by digest and provide Python, Poppler and libseccomp. Use `docker build --network=none --pull=false --build-arg BASE="$APPROVED_BASE_DIGEST" -f Containerfile -t rag-lab-search:0.3.0rc3 .` from that directory only. Pin the resulting image digest. Run without privileges or host networking, with a read-only root, temporary scratch space and a colocated TLS proxy sharing its loopback namespace. Mount the store and policy directories read-only for UID 10001 and the pre-created feedback file writable only to that user. Deny service egress. This recipe needs a reviewed base, dependency lock, image and staging test before shared use.

## Verify and recover

Use immutable version names. Stage the next version separately, verify it, then explicitly allow its identity and the checked prior identity in the current access policy. The mounted parent directory must reflect atomic updates. Test an allowed query, a disallowed title, exact page links and two overlapping sessions before moving traffic.

```bash
"$PY" -m rag_lab.cli doctor --backend bm25 --artifact-root "$STORE/versions/v2"
"$PY" -m rag_lab.cli activate --store "$STORE" --version v2
"$PY" -m rag_lab.cli rollback --store "$STORE"
"$PY" -m rag_lab.cli doctor --backend bm25 --artifact-root "$STORE/versions/v1"
```

Activation and rollback verify the destination and publish one fsynced pointer change. A repeated rollback toggles to the other version. Check the returned identity. Never roll back the live access policy, consent, tokens, accounting database or revocations. To restore application code, stop traffic, switch to the prior verified wheel or image with its corresponding supported bundle, keep the current ACL and restart. Sessions are in memory and expire on restart. Recheck readiness, a revoked link and an authorized search. Quarantine a suspect digest. After a confirmed access failure, close the listener, revoke affected credentials, invalidate sessions and retest before reopening. Never repair a published index in place.

For a critical answer error or provider incident, atomically disable `generation`, remove affected `cloud_editions`, disable judging in its separate operator policy and disable new admissions in the authority. Preserve all receipts and reservations. The application continues serving authorized local search. A failed quotation request is consumed for that turn. It does not retry. If search itself is unsafe, set `search` false and take the listener out of rotation.

Monitor 503s, denials, authentication failures, p50 and p95 search and answer latency separately, missing requested sources, clarifications, rejected claim categories, abstentions and trace-linked feedback. Suppress request paths, query strings, bodies, cookies and PDF content at the proxy. Service logs contain opaque trace IDs, backend, elapsed time, counts and rejection categories. Persist only category, trace and timestamp for feedback. Protect and rotate this file. Assign an owner and retention period before opening access. A confirmed identity, page or permission fault blocks release. Investigate sustained warm p95 above 500 ms for BM25 or 2 s for the comparison path.

## Reproduce the private measurements

Use a new `RUN` as above from the checkout. Benchmark tools require the owner's local studies and emit protected per-question data. Do not upload their outputs. The older study named `confirmation` is exposed development data. The existing pinned inputs are in the private path listed in the engineering report. Use `PIN_RUN` to point to its `staging-01/run.json`. Rebuilding a new store needs roughly 1 GiB plus temporary scratch space. Only the neural commands need the separate PyLate interpreter with local weights.

```bash
NEURAL="$HOME/my-jupyter-env/bin/python"
"$PY" -m scripts.copilot.audit --output "$RUN/recorded"
"$PY" -m scripts.copilot.replay_answers --output "$RUN/answers"
"$PY" -m scripts.copilot.staging --pins "$PIN_RUN" --output "$RUN/staged"
for setname in m5 six pilot; do
    "$PY" -m scripts.copilot.controls "$setname" bm25 --store "$RUN/staged" \
      --output "$RUN/controls/$setname-bm25"
    "$NEURAL" -m scripts.copilot.controls "$setname" colbert --store "$RUN/staged" \
      --output "$RUN/controls/$setname-colbert"
    "$NEURAL" -m scripts.copilot.experiment "$setname" --store "$RUN/staged" \
      --bm25 "$RUN/controls" --colbert "$RUN/controls" --output "$RUN/experiment/$setname"
    for backend in bm25 colbert comparison; do
        exe="$NEURAL"
        if test "$backend" = bm25; then exe="$PY"; fi
        "$exe" -m scripts.copilot.parity "$setname" "$backend" --store "$RUN/staged" \
          --experiments "$RUN/experiment" --output "$RUN/parity/$setname-$backend"
    done
done
"$PY" -m scripts.copilot.report --input "$RUN/experiment" --output "$RUN/report"
"$PY" -m scripts.copilot.aggregate --input "$RUN" --output "$RUN/verified"
"$PY" -m scripts.copilot.load --store "$RUN/staged" --backend bm25 --output "$RUN/load-bm25"
"$NEURAL" -m scripts.copilot.load --store "$RUN/staged" --backend comparison --output "$RUN/load-comparison"
"$NEURAL" -m scripts.copilot.load --store "$RUN/staged" --backend comparison \
  --workload comparisons --output "$RUN/load-comparisons-only"
```

The audit verifies archived identities and recomputes metrics. The control commands perform fresh ranking with the legacy scope mode. Parity uses the CLI handler and authenticated application independently with real serving rules. The original question, permitted selections and registry are the only scientific inputs to runtime. The experiment compares matched-depth candidates and repacks the fixed candidates separately. The default load test measures five authenticated readers in process on the full staged collection. It excludes HTTP, browser rendering and Cloud work. A `--workload comparisons` sensitivity check is separate from the mixed-workload gate.

For the primary comparison, read `paired_colbert` in `verified/aggregate.json`. The supplementary `bm25-complementary-measurements-v2` experiment repacks only the lexical candidates and reports `paired_bm25`. It has no serving switch. The report checks that both selectors preserve the order and cost of the original lookups and leave other questions unchanged. Use `serving` for user-facing coverage, which charges answerable clarifications as misses. The compatibility tables retain the archived fallback behavior.

For a second measurement, include form handling, CSRF checks, session cookies and server-side HTML rendering. This requires the `search` extra and `httpx` in the executing interpreter. Each of five in-process ASGI clients signs in once. Each timed request ends when its complete HTML response arrives. The harness checks the history, trace and every excerpt link before the next search. It opens no listener and excludes proxy, network, browser layout and PDF rendering time. The first search is separate from the 500 timed requests. On hosts where thread wakeups are restricted, a five-millisecond timer bounds event loop waits.

```bash
"$PY" -m scripts.copilot.load --asgi --store "$RUN/staged" --backend bm25 \
  --compare "$RUN/load-bm25" --output "$RUN/asgi-bm25"
```

### Optional CPU worker

Leave `neural_threads` unset or null for standard operation. A positive integer on a neural backend selects one first-in, first-out ranking worker with that many Torch CPU threads. The worker rechecks permissions after any queue wait. It performs no result caching. The CPU budget cannot exceed the process affinity. The index, model, source filters, candidate depth and selector stay fixed. Use a dedicated process for neural serving.

The queue accepts up to eight waiting searches. By default, a search that
waits three seconds gets a retry form and no result. The active search may
take longer. In the load summary, warm p95 and queue wait are for completed
requests. Refusals have their own count and timing. The workload meets the
latency target only with zero refusals. `--compare` checks the ordered
candidates and exact context of every request that completed in both runs.

The following reproduces the host-specific performance check with one hardware thread per physical core on the measured Ryzen host. Recheck the topology, pinned runtime, system allocator library, memory headroom and access policy before using another machine. Only preload an independently verified local library. Omit the `LD_PRELOAD` assignment for the system allocator comparison. These process settings are separate from the BM25 deployment example.

```bash
env OMP_WAIT_POLICY=PASSIVE LD_PRELOAD=/usr/lib/libtcmalloc_minimal.so.4 \
  taskset --cpu-list 0,2,4,6,8,10 "$NEURAL" -m scripts.copilot.load \
  --store "$RUN/staged" --backend comparison --neural-threads 6 \
  --compare "$RUN/load-comparison" --output "$RUN/load-worker"
```

The command fails if any candidate order, context digest, missing count or question order differs from the standard run. For the rendered test, add `--asgi` to that command and use a new output directory such as `"$RUN/asgi-comparison"`. The neural interpreter also needs Starlette and Jinja for this test and for serving. For a local operator test, use the same process settings and interpreter with `-m rag_lab.cli serve`, a verified private store and a private settings file selecting `comparison` and `neural_threads` of 6. Keep the listener closed to shared users pending independent approval. Restore the default process environment and a null worker setting to undo this tuning.

## Blinded evidence audit

Use a new private output root under `data/benchmarks` with `umask 077`. These commands run locally. They never dispatch to a provider. The simulation uses a temporary ledger and scripted uncertainty.

```bash
"$PY" -m scripts.copilot.review_evidence prepare --store "$STORE" --output "$RUN/review"
"$PY" -m scripts.copilot.review_evidence audit --store "$STORE" \
  --packet-dir "$RUN/review" --simulate --output "$RUN/screen"
```

Give each reviewer only `blind.private.json` and a separate copy of `form.private.json`. Keep the key, prior grades, screening notes and operator outputs restricted. Use the [review instructions](copilot_recovery_plan.md#offline-reproduction-for-operators). Use `--screening` only for the operator's sealed-packet-matched assistant notes. They have no vote. Optional `--receipts` reads a sealed `copilot-archived-reviews-v1` archive for an approved workload. Each row contains a case key, a frozen call with its exact UTF-8 body and the corresponding receipt when available. Validate the ledger and provenance separately. No archived model decision can change a reference.

```bash
"$PY" -m scripts.copilot.review_evidence audit --store "$STORE" \
  --packet-dir "$RUN/review" --forms "$FIRST_FORM" "$SECOND_FORM" --output "$RUN/human"
```

Check both identities and the original pages independently. A separate adjudicator may approve an agreed alternative with unambiguous quotes. Preserve disagreement, uncertainty and flagged support for further inspection. For a new version, the adjudicator records the human-only audit identity in `report`, their identity in `adjudicator`, a timezone-aware ISO timestamp in `reviewed_at` and the specific eligible row bindings in the `approved` array. Rerun the same human audit with `--adjudication "$DECISION"` and a fresh output directory. The separate `adjudicated.private.json` holds both scores for each archived arm and revised references. Preserve the old version.

## Reviewer workflow

Keep all inputs on a restricted machine. The blank template is deliberately incomplete. No approval is implied by a hash or by validation. Reviewers work independently of the author and of one another. The operator verifies their identities and sign-off records outside the files. Keep a single protected exclusion history across studies and a durable one-use directory at `data/benchmarks/copilot-blind-runs`. Before retrieval, the search runner records the draft digest and each normalized question digest under an exclusive lock. Reordering or recasing questions cannot create another attempt. An interrupted run stays consumed. Preserve these markers along with the history during upgrades and rollback.

```bash
"$PY" -m scripts.copilot.review packet --purpose search --output "$RUN/search-intake"
"$PY" -m scripts.copilot.review packet --purpose pilot --output "$RUN/pilot-intake"
"$PY" -m scripts.copilot.support blank --output "$RUN/support-intake"
```

For search, author at least 40 new questions in eight or more disconnected family groups. Include at least 16 answerable comparisons and eight ambiguity or missing-evidence cases. Set the draft's `policy` to the single preselected option before validation. For `sections`, `adjacent` or `comparison`, use `"$NEURAL"` in place of `"$PY"` for validation, freeze and search. For the separate 32-question pilot use 16 comparisons, four ordinary questions, four linked neutral/reversed pairs and four negatives. Use one canonical family for related papers and editions, and one `related` group for paraphrases and paired premises. Compared papers always join a component. Check aliases, preprints, revisions, translations, paraphrases and any additional previously seen data manually. The validator can detect recorded identities and declared links only.

For each item verify the exact question, required paper IDs, expected disposition, answerability, source family, critical-error criteria and each atomic fact. Inspect the physical PDF, including the table caption, condition and units. Record exact quotes, edition SHA-256, physical page, matching passage IDs and every sufficient alternative. IDs in one inner set are all required. Different sets are alternatives. Use `clarify` for ambiguous scope. Use `gap` with an explicit missing paper and, for a missing field, its exact requested property. Complete a new draft in private storage and validate before handing out forms.

```bash
DRAFT="$RUN/search-draft.private.json"
HISTORY="$RUN/search-intake/development.private.json"
"$PY" -m scripts.copilot.review validate --store "$STORE" --draft "$DRAFT" \
  --history "$HISTORY" --output "$RUN/validated"
# After independent review only, use completed, separately retained copies of the bound form.
"$PY" -m scripts.copilot.review freeze --store "$STORE" --draft "$DRAFT" --history "$HISTORY" \
  --reviews "$REVIEW_A" --output "$RUN/frozen"
# Run this once, after locking software, rules, corpus and the reviewed cohort.
"$PY" -m scripts.copilot.review search --store "$STORE" --freeze "$RUN/frozen" \
  --output "$RUN/blind-search"
```

Review every row against its digest. Record reviewer identity, approval, timezone-aware timestamp and discrepancies. Changes require revalidation and new forms. Search requires an independent reviewer. The pilot and later confirmation require two. For each later intake, pass the previous freeze's `history.private.json` and both reviewed forms. Only the query-only view goes to the runtime. Use the PyLate interpreter for a locked comparison policy. Keep hidden references, nested sufficient sets, reviewer identity and arm mapping away from retrieval and generation.

For claim support, include verbatim positives and difficult negatives on the same page, different experiments, numbers, signs, units, premises and unsupported paraphrases. The reviewer checks the claim against its own cited passage and requested field. Label each `supported`, `unsupported`, `contradicted` or `uncertain`. Record uncertainty and disagreement explicitly.

```bash
"$PY" -m scripts.copilot.support prepare --store "$STORE" --draft "$PAIR_DRAFT" --output "$RUN/pairs"
"$PY" -m scripts.copilot.support score --store "$STORE" --draft "$PAIR_DRAFT" \
  --packet "$RUN/pairs/packet.private.json" --reviews "$PAIR_A" "$PAIR_B" --output "$RUN/support-scores"
```

The local screen measures literal support errors and false rejections. It withholds quotations when the page offsets suggest a cut sentence or number. A page break, abbreviation or missing context can still make interpretation uncertain. No automatic semantic approval exists. Keep paraphrases disabled. Human audit after a pilot includes every critical flag, disagreement, abstention and invalid judgment plus a seeded random quarter of remaining outputs. Report unresolved cases and reviewer disagreement before interpreting any model comparisons. Size a disjoint confirmation using observed variance, dependence and attrition. Generate its empty intake with `review packet --purpose confirmation --size "$N"` using the same module invocation and a new output path. The pilot alone cannot authorize general answers.

## Test the default-off answer and accounting paths

```bash
"$PY" -m scripts.copilot.failures --output "$RUN/failures"
"$PY" -m scripts.copilot.rehearse --output "$RUN/rehearsal"
"$PY" -m pytest -q -p no:cacheprovider tests/test_copilot_dispatch.py tests/test_copilot_review.py
```

These commands create exclusive temporary simulation ledgers, mock token counts and mock transports. They never open the project ledger. The rehearsal deliberately gives both arms the same lexical ranking on invented papers. It tests control flow only. The sender packet and evaluation map are sealed separately. Never send a map or reviewer decisions to a generator.

The search web entry point creates no live sender, even when a flag is changed. An approved deployment would require an explicitly injected `QuotedAnswers(Dispatcher(...))` and an authority configured for interactive traffic. The reader must request a quotation after local search. The dispatcher enforces a 30-second total limit and at most one inference request for that turn. It withholds unverifiable responses. No model judges, repairs, fallback or tools run during a user request.

Before **any** live phase the budget owner must check project, allowed external processing, identity, billing and outstanding liabilities, credits and expiration, gross prices, tier, region, organization limits, model revision, multipliers, competing traffic and reserved contingency. Keep a least-privileged workload identity outside the serving image. Require independent evidence for each check. Explicitly allocate the new activity under the shared project ceiling. Never initialize a second ledger to obtain capacity. No historical or simulated approval is transferable.

The approved counting and sending paths require the same `StandardCloud` instance bound to the current `Authority` and a permission check for each body or attempt. The counter rechecks billing freshness and suspension before sending text and after receiving its estimate. Simulation callbacks cannot qualify an actual count. If the authority is unavailable, expired, halted or superseded, keep processing local.

Freeze a scientifically eligible challenger, references, grouping, scoring rules, model, exact prompts and output schemas before quoting. Verify the prompt count workflow is authorized before any text leaves the host. Apply framing headroom and reject oversized inputs. Approve the exact generation packet and gross quote. Include the first four pairs in the 32. Check only operating validity after that batch and stop on failure. The provisional full-phase floor is 61 of 64 valid dispositions, counting local abstentions in generation and requiring actual valid judgments in judging. Confirm this floor before a real freeze. Do not add calls to replace failures. Freeze the blinded judge packet only after generation, with the actual displayed text and exact synthesis evidence, then obtain its own approval. A changed judge contract requires independent requalification.

Use `Authority.metrics()` to monitor queue depth, p95 wait and transport time, starts, adjusted tokens per rolling minute, 429s, missing rows and reserved versus settled micro-USD by phase and model. A measured usage estimate does not settle money. On restart, check job state and the sealed packet before resuming. Only an eligible queued identity may start. Preserve in-flight rows until the worker is checked. On confirmed worker loss, record the interruption as uncertain and reconcile individually using documented billing evidence. Zero settlement needs affirmative evidence. Never resend an uncertain, rejected, completed or truncated attempt. A truncated result remains missing in its original arm.

A transient 429 halves the start rate and requires review. Respect the longest provider delay, local backoff and pacing limit. After three consecutive rejections pause for at least five minutes. A quota failure requires verification of reset or capacity change for its actual scope, including both models for shared or unknown limits. Resume with one eligible unsent identity. Verify receipts and pacing before continuing. Do not change tier, model or provider. Flash and Hydrogen have independent queues. Interactive work takes priority over evaluation within a model. Hydrogen is disabled absent its own approval, pricing, cache-write, availability and qualification checks.

## Build, inspect and test

From the checkout, use a local toolchain with the build frontend and setuptools installed. `WHEELHOUSE` must contain the approved dependency wheels. Never use an old distribution directory as the build destination.

```bash
"$PY" -m pip check
"$PY" -m pytest -q -p no:cacheprovider
"$PY" -m scripts.copilot.distribution prepare "$RUN/source"
"$PY" -m build --no-isolation "$RUN/source"
"$PY" -m scripts.copilot.distribution inspect "$RUN/source/dist"
VENV=$(mktemp -d /tmp/rag-search-wheel.XXXXXXXX)
python3.14 -m venv "$VENV"
WHEEL="$PWD/$RUN/source/dist/rag_lab-0.3.0rc3-py3-none-any.whl"
"$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" "${WHEEL}[search]"
"$VENV/bin/python" -m pip check
REPO="$PWD"
(cd "$VENV" && unset PYTHONPATH && "$VENV/bin/python" -I "$REPO/scripts/copilot/wheel_smoke.py")
"$PY" -m scripts.copilot.deployment --venv "$VENV" --output "$RUN/namespace"
"$PY" -m scripts.copilot.browser --output "$RUN/browser"
```

Repeat the installed-wheel check with a separate Python 3.11 venv. The local deployment test requires Bubblewrap, local BGE tokenizer bytes and permission to create an isolated user and network namespace. It mounts an installed wheel, two synthetic non-demo bundles and an ephemeral access policy read-only. Five readers check rollback and current revocations. The browser test requires Node with Playwright, installed Chromium and local loopback permission. Set `NODE_PATH` and `CHROMIUM_EXECUTABLE` if installed outside their usual locations. It opens only a temporary synthetic server, rejects external requests and writes private screenshots. The older full-stack smoke uses `scripts/package_smoke.py` in an environment with the `rag` extra.

Keep distribution checksums, runtime and dependency versions, manifests, traces, test output and review records private. The archive inspection checks package bytes, allowed paths, core metadata and the wheel's installed-file hashes. It does not establish third-party licenses or current vulnerability status. Obtain a release-owner license decision, a dependency and image review and explicit data-use approvals before distribution.
