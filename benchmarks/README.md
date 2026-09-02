# Benchmarks

Three benchmarks, each scoring a different layer:

1. **Retrieval** (`run_benchmark.py`, over `queries.json`) — *did RAG surface the right
   chunks?* No LLM, cheap and deterministic. Covered first, below.
2. **Chat generation** (`run_chat_benchmark.py`, over `queries.json`) — *given the chunks it
   retrieved, how good is the chatbot's answer?* An independent LLM judges each answer
   against the retrieved context. See [Chat generation benchmark](#chat-generation-benchmark-llm-as-judge).
3. **Multi-agent tiering** (`run_agent_benchmark.py`, over `agent_queries.json`) — *did the
   turn go down the right path at all, and what did that cost?* Drives the real 3-way
   router and the per-tier answer path. See [Multi-agent tiering benchmark](#multi-agent-tiering-benchmark).

The first scores the *retriever*, the second the *chatbot*, the third the *routing and
orchestration* around both. Only the third can catch a turn that was answered well on the
wrong tier — which is what makes it the expensive one, and the one with the cost controls.

## RAG retrieval benchmark

A small, reproducible benchmark for this project's **retriever**: a set of
queries, each with a known set of relevant ("gold") chunks, run against the live
Postgres + pgvector store. It measures **whether the gold chunks were retrieved**
(recall / hit / MRR) and **how fast** (embed vs. search latency, throughput). No
LLM is involved — runs are cheap, deterministic, and directly comparable across
index methods.

The benchmark reads the corpus chunks straight from the live `chunks` table (the
same data the app serves) — no separate corpus file, no re-embedding. Search is
read-only, so a run never writes to your database.

## What's here

| File | Purpose |
|------|---------|
| `queries.json` | The labeled query set, shared by both benchmarks (see schema below). |
| `metrics.py` | Pure, side-effect-free metric functions (recall@k, precision@k, hit@k, MRR, latency summaries). |
| `run_benchmark.py` | Retrieval runner: read chunks from the DB → resolve gold → embed + search each query → score. |
| `judge.py` | The LLM-as-judge: prompt + structured-output schema + judge client for the chat benchmark. |
| `run_chat_benchmark.py` | Chat runner: drives the real `ChatService` per question → judges the answer against the retrieved context. |

## How relevance is labeled

Recall needs ground truth: for each query, *which chunks are relevant?* Hard-coding
chunk indices would break the moment the corpus was re-ingested (chunk ids are
random and regenerated each time), so instead each query lists **`gold_needles`** —
short verbatim phrases that only appear in a relevant chunk. The runner marks a
chunk as gold when its text contains one of those needles, resolving them to chunk
ids. Because the query set ties to *content*, not ids, it keeps working after a
re-ingest.

Matching is **parser-tolerant** (`benchmarks/textmatch.py`, shared with the chat
benchmark): both sides are normalized (whitespace/punctuation/HTML-entity-insensitive)
before the substring test, so a needle authored against the old pypdf parse still
resolves against the reflowed Docling/OCR text when only the *surface* differs
(`"17 .1"` ≡ `"17.1"`, `"R&amp;D"` ≡ `"R&D"`). A genuinely **reworded** sentence still
fails to match — so it surfaces for re-anchoring rather than silently resolving to the
wrong chunk (see the re-anchor assist under Notes).

`queries.json` schema (per query):

```jsonc
{
  "id": "ai-private-investment-2025",     // stable identifier
  "query": "How much did U.S. private ...", // what we send to the retriever
  "category": "AI",                        // expected source industry (for category-hit@1)
  "gold_needles": ["...$285.9 billion..."], // verbatim phrase(s) marking a relevant chunk
  "gold_type": "prose",                    // optional: "prose" (default) | "figure" — the
                                           //   answer's chunk kind; metrics split on it
  "expected_missing": false                // optional: true = fact known-absent from the
                                           //   corpus; tracked, not scored, no hard-fail
}
```

Two optional fields keep the set honest across parser/corpus changes:

- **`gold_type`** (`"prose"` default | `"figure"`) — whether the answer lives in prose or a
  chart/figure chunk. Once any `figure` query exists, the summary reports recall/mrr **split by
  type**, so a change that helps figures but costs prose (chunk coalescing, the figure backfill)
  shows *both* effects instead of only the prose loss.
- **`expected_missing`** (`true` marks a known content gap — a missing source document, or a
  figure value the backfill dropped) — the query is tracked and reported but **not scored**, and
  a run does **not** hard-fail on it. Clear the flag once the content is recovered; if it resolves
  while still flagged, the runner warns that the flag is stale.

## Running it

Needs `DATABASE_URL` set (the live Postgres store) and `RAG_PROVIDER` set to the
**same provider that populated the table** — its embedder must produce vectors of
the matching dimension or pgvector rejects them. Use the project virtualenv.

```bash
# Default run: query the live pgvector store, score recall + latency.
python benchmarks/run_benchmark.py

# Tag a run and save it, to compare index methods (see below):
python benchmarks/run_benchmark.py --label pg-seqscan --out pg.json
```

Useful flags: `--label TEXT` (names the run in the output), `--provider
{anthropic,bedrock}` (override `RAG_PROVIDER`), `--k N` (top-k, default
`CHAT_RETRIEVAL_K`), `--limit N` (first N queries), `--queries PATH`, `--out PATH`
(write full results as JSON).

### Comparing index methods

This benchmark is built to compare retrieval index methods on the same data. Run
it once per method with a distinct `--label` and `--out`, then diff the JSON files.
For example, a sequential scan vs. an HNSW index:

```bash
# Baseline: no index -> Postgres sequential scan (exact nearest-neighbor).
python benchmarks/run_benchmark.py --label pg-seqscan --out pg-seqscan.json

# Add an approximate index on the chunks table, then re-run:
#   CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
python benchmarks/run_benchmark.py --label pg-hnsw --out pg-hnsw.json
```

Each run prints a `SETUP:` line and records the same block under `config` so a saved
run is self-documenting: `timestamp`, `label`, `provider`, `embedder` + `embed_dim`,
`k`, `queries_file`, `n_queries`, and `n_chunks` (corpus size). The `summary` holds
the recall/latency numbers. The query set and gold set are unchanged between runs, so
any difference in recall or `search_ms` is purely the index method. An exact scan returns true nearest neighbors; an approximate index
(HNSW/IVFFlat) trades a little recall for much lower `search_ms` — exactly the
tradeoff this benchmark surfaces.

## Metrics

- `recall@{1,3,k}` — fraction of a query's gold chunks found in the top-k.
- `hit@{1,3,k}` — did *any* gold chunk land in the top-k (success rate).
- `precision@k` — fraction of the top-k that is gold.
- `mrr` — mean reciprocal rank of the first gold hit (ranking quality).
- `category_hit@1` — did the #1 result come from the expected industry.
- `embed_ms` / `search_ms` / `latency_ms` — per-query timing (mean / median / p95 /
  min / max), with the embed and vector-search steps timed separately so a slow
  embedder can be told apart from a slow store scan.
- `throughput_qps` — `1000 / mean(latency_ms)`, queries served per second at this
  corpus size.

## Notes & limitations

- The corpus is whatever is currently in the `chunks` table. After re-ingesting, every
  `gold_needle` must still resolve. If one doesn't, the runner distinguishes two cases: a query
  flagged `expected_missing` is reported as a known gap and the run continues; any *other*
  unresolved needle is **benchmark rot** (the parser reworded the text) and still fails the run —
  but with a guided **re-anchor assist** that runs the app's hybrid search on the needle and prints
  the nearest current chunk text, so you copy a fresh verbatim phrase into `queries.json` (or, if
  nothing is found, mark the query `expected_missing`). Pure surface drift (spacing, punctuation,
  HTML entities) no longer breaks a needle — the matcher normalizes it away.
- `search_ms` is the real pgvector latency (distance op + SQL round trip). With no
  index on `chunks` it reflects a sequential scan; add an HNSW/IVFFlat index to
  benchmark approximate search.

---

# Chat generation benchmark (LLM-as-judge)

Where the retrieval benchmark asks *"did RAG surface the right chunks?"*, this one
asks the orthogonal question: **given the chunks it retrieved, how good is the
chatbot's answer?** For each question it runs the **real** chat pipeline — the same
`ChatService` the app serves (route → rewrite → retrieve → filter → generate) — then
an **independent judge model** (default `claude-opus-4-8`) scores the answer.

The judge scores **two decoupled axes** so one harness answers both questions you
can ask of a RAG chat — *is the final answer right?* and *did the bot stay faithful
to what it retrieved?* This is what lets you compare a retrieval technique (query
rewriting) **and** isolate the chatbot, from the same run.

Using a separate, stronger judge model — a different API from the chatbot's own —
avoids the self-evaluation bias of a model grading its own output.

## How the judge scores (rubric)

The judge returns a structured verdict per answer (integers 1–5), via the
Anthropic structured-outputs schema in `judge.py`:

- `correctness` — does the answer match the **gold answer** (from `gold_needles`)? Graded on meaning, not wording. **Declining when the gold answer exists scores low** — a miss is a miss. *This is the end-to-end signal a retrieval change moves.*
- `groundedness` — is every claim in the answer supported by the **retrieved context**? (faithfulness / hallucination check; independent of correctness)
- `citation` — did it cite sources as `[n]` against the numbered passages, as instructed?
- `context_sufficient` — *diagnostic only*: did the context actually contain the answer? It must not move the scores; it's used to split the report.

The two axes are deliberately independent: a correct-but-ungrounded answer (high
`correctness`, low `groundedness`) flags the bot answering from outside knowledge
rather than the retrieved context.

## Running it

Needs `DATABASE_URL` (the live store to retrieve from), `RAG_PROVIDER`
(`anthropic`/`bedrock`, the chat model + embedder — same constraint as the
retrieval benchmark), and `ANTHROPIC_API_KEY` for the **judge**, which always calls
the Anthropic API directly regardless of provider. Costs real tokens: one chat turn
(whatever the `ChatService` does) plus one judge completion per question.

```bash
# Score the chatbot as the backend currently behaves.
python benchmarks/run_chat_benchmark.py

# Quick smoke run on the first few questions.
python benchmarks/run_chat_benchmark.py --limit 5

# Run the same chat pipeline against Milvus instead of pgvector.
python benchmarks/run_chat_benchmark.py --backend milvus --label milvus --out milvus.json
```

Useful flags: `--backend {pgvector,milvus}` (which live store the chatbot retrieves
from, default `pgvector` — same choice the retrieval benchmark exposes),
`--rewriter {llm,noop}` (the technique under test, see below),
`--label TEXT` / `--out PATH` (tag and save a run), `--judge-model ID`,
`--chat-model ID` (the model under test), `--provider {anthropic,bedrock}`, `--k N`,
`--limit N`, `--queries PATH`. With `--backend milvus`, `DATABASE_URL` is only used
(best-effort) to record the corpus size in `config`, not required.

## Comparing techniques (hot-swappable)

This is what the harness is built for. The chat pipeline is ports-and-adapters, so
techniques are swappable without editing the runner:

- **Query rewriter** — hot-swappable from the CLI via `--rewriter NAME`, which picks
  an entry from the `REWRITERS` registry at the top of `run_chat_benchmark.py`. Two
  ship today: `llm` (production `LlmQueryRewriter`, the default) and `noop` (baseline,
  passes the question through). The choice is written to the run's `config`.
- **Router / relevance filter** — already configurable via `CHAT_ROUTER` and
  `CHAT_RELEVANCE_THRESHOLD` (env), since `build_chat_service` reads them from settings.
- **Anything else** — because the benchmark drives the **real `ChatService`**, any
  backend change not exposed as a flag (a new prompt, a reranker) is reflected too;
  just re-run before and after.

**Add a technique:** implement a `QueryRewriter` adapter in the backend (e.g. in
`core/chat/adapters/rewriting.py`), then add one line to `REWRITERS`:

```python
REWRITERS = {
    "llm": LlmQueryRewriter,
    "noop": lambda _llm: NoOpQueryRewriter(),
    "hyde": lambda llm: HydeQueryRewriter(llm),   # <- your new technique
}
```

It's then selectable as `--rewriter hyde` and recorded in `config`. Hold the judge,
gold set, and chat model fixed across runs and diff the JSON:

```bash
python benchmarks/run_chat_benchmark.py --rewriter noop --label baseline --out baseline.json
python benchmarks/run_chat_benchmark.py --rewriter hyde --label hyde     --out hyde.json
```

> ⚠️ The shipped `LlmQueryRewriter` only condenses **follow-ups**, so on these
> single-turn questions `llm` and `noop` score **identically** — it returns the
> question unchanged with no history. A technique only moves the metrics here if it
> rewrites *standalone* queries (expansion, HyDE, …), which is the usual case for a
> retrieval-side rewrite.

Read the diff on two axes:

- `correctness` / `correctness_pass_rate@4` / `rag_hit_rate` / `context_sufficient_rate`
  **rise** when the change feeds the chatbot better context — this is the change's
  payoff (a better query surfaces the answer more often, so the final answer is right
  more often).
- `correctness_when_context_sufficient` (the bot's extraction skill on the cases where
  the answer *was* retrieved) and `groundedness` are intrinsic to the chat model and
  should stay roughly **flat**. If they move, the judge or chat model changed, not the
  retrieval.

## Output

`--out` writes `{config, summary, rows}`, and a `SETUP:` line with the same `config`
prints at the start of every run. `config` captures the full experiment setup so a
saved run is self-documenting and diffs are unambiguous: `timestamp`, `label`,
`provider`, `chat_model`, `judge_model`, `judge_max_tokens`, `embedder` + `embed_dim`,
`rewriter`, `router`, `relevance_threshold`, `history_turns`, `k`, `queries_file`,
`n_queries`, and `n_chunks` (corpus size in the live store). `summary` holds the
metrics below; `rows` is the per-query detail (scores + the judge's rationale).

## Chat metrics

- `correctness` — mean judge score (1–5) against the gold answer. **The headline
  end-to-end metric.**
- `correctness_pass_rate@4` — fraction of answers scoring `correctness >= 4`.
- `groundedness` / `citation` — mean judge scores (1–5): faithfulness to the context,
  and citation discipline.
- `rag_hit_rate` — fraction of queries where a gold needle landed in the retrieved
  context (the premise check, and the payoff signal for a retrieval-side backend change).
- `context_sufficient_rate` — fraction the judge deemed answerable from the context.
- `correctness_when_context_sufficient` — mean `correctness` restricted to those cases
  (the cleanest read on the chatbot's generation skill, retrieval noise removed).
- `retrieve_ms` / `generate_ms` / `judge_ms` — per-step timing (mean / median / p95
  / min / max), taken from the `ChatService` step timings plus the judge call.
- `errors` — judge calls that failed (refusal/transport); recorded per row and skipped.

## Notes & limitations

- `correctness` uses `gold_needles` as the reference answer. They're verbatim answer
  facts, so they work well as ground truth — but if you reword a query, keep its
  needle a faithful statement of the answer or `correctness` will misjudge.
- A high `correctness` with low `groundedness` means the bot answered from outside
  knowledge, not the retrieved context — worth checking before trusting a
  retrieval-change comparison (the answer was right *despite* retrieval).
- Scores are LLM judgments: not bit-for-bit reproducible. Keep the judge model
  fixed across runs you intend to compare, and prefer the aggregate metrics over
  any single row.
- The runner mirrors `deps.get_chat_service` but swaps in an **in-memory**
  conversation store, so benchmark turns are never written to your database. If you
  add a chat component to `deps`, mirror it in `build_chat_service` to keep the
  benchmark faithful.
- Each question runs **single-turn** (no history), so follow-up condensing isn't
  exercised — this measures one-shot answering.

---

# Multi-agent tiering benchmark

`run_agent_benchmark.py` over `agent_queries.json`. Every other benchmark assumes the turn
already took the right path; this one tests that assumption. It runs the real `LlmRouter`,
scores the tier it chose against `expected_tier`, then answers on that tier and grades the
answer where ground truth exists.

**It is the paid one, and the only one that can cost real money by accident.** A full run is
about $6 and the complex tier is most of it — one complex turn is a planner call, a fan-out
of subtask calls, possibly several web searches, and a synthesis. Read the cost controls
below before running it.

## The query set

| field | meaning |
|---|---|
| `id` | stable identifier; `--only` and `--exclude` select on it |
| `query` | what the router and the answer path actually receive |
| `expected_tier` | `simple` (no lookup) · `retrieve` (one KB lookup) · `complex` (decompose into a plan) |
| `gold_needles` | *optional.* Verbatim corpus phrases. Present ⇒ the answer is graded |

23 queries: 3 simple, 7 retrieve, 13 complex. **12 carry `gold_needles`** (5 retrieve,
7 complex).

Two things about that split are deliberate:

- **The complex tier was ungraded until 2026-08-26.** It is ~80% of a run's spend and
  carried zero needles, so most of what a run paid for produced no judged evidence.
  Seven complex queries now carry the figures their comparison must rest on.
- **The three `probe-current-*` queries carry no needles on purpose.** They are
  single-lookup questions about current events the corpus *cannot* answer, and they exist
  because the set previously had no example of the case the web-search router cue defends —
  which made deleting that cue score a perfect 20/20. They are scored on **routing only** —
  they contribute to `routing_accuracy` and `complex_recall` but never to the judge axes —
  and they stay in the paid baseline for that signal (see [the baseline
  recipe](#the-paid-baseline-recipe)).

## Authoring a gold needle

A needle is a verbatim phrase from the corpus that a correct answer must contain. It does two
jobs: it decides `rag_hit` (did retrieval surface the chunk?) and it is the reference answer
handed to the judge. **A bad needle makes the gate lie in both.**

**Run `scripts/check_needles.py`. Do not hand-verify.** It checks the two things that
must both hold, and the second is the one prose kept failing to convey:

```bash
python scripts/check_needles.py --check                       # existence + retrieve-tier reach
python scripts/check_needles.py --run documentation/agent-baseline-<date>.json
```

| check | question | how it fails |
|---|---|---|
| **exists** | is the fact in the corpus, and distinctively? | 0 chunks = never resolves, query silently ungraded · >12 = matches noise |
| **reaches** | does *this query's* retrieval return it? | the answer is graded against a fact it never saw |

**Existence is not reachability, and that distinction cost a $7.52 run.** This section used
to teach only the chunk count and call it sufficient. It is not. `$285.9 billion` sits in
exactly 3 chunks — a textbook pass — yet under the shipped strategy router the query "How
much did U.S. private AI investment reach in 2025?" never ranks that chunk into the top *k*.
The needle resolves, the retrieval misses, and `rag_hit` is false for a fact that is
demonstrably in the corpus. Every bad needle written in August passed the old check.

**Why the tool imports the benchmark's components instead of building its own.** Reachability
is only meaningful against the retrieval a paid run will actually use. Hand-rolling a
`RetrievalService` to check against is precisely how the benchmark came to retrieve
differently from the app (fixed vs. LLM strategy routing — see the note in
`build_components`), and a checker with the same drift would certify needles for a stack
nobody runs.

**Complex queries need a run.** Their retrieval happens inside planner-written subtasks, not
on the query text, so reachability is undefined until a plan exists. `--run` reads the `plan`
each query produced — recorded since 2026-08-29 — and checks the needle against those actual
sub-questions. Against an older run the tool says `unknown (run predates plan recording)`
rather than guessing.

**Reachability still is not correctness.** A needle can exist, be distinctive, be reachable,
and remain wrong — because it answers a *different question* than the one asked. That is what
put five complex queries at `correctness=1` on 2026-08-29: "market size" questions given
net-income and private-investment figures. The tool prints each query's `asks:` line beside
its needles precisely so a human reads them together. **No tool decides this one.**

**Why the existence floor exists.** The needle for `retrieve-ai-incidents` was the bare string
`233`, in **228 of 38,434 chunks** — page numbers, table cells, and, ranked above the real
answer, the line number in `Appendix I. State of AI Incident Tracking and Disclosure 233` from
a NIST document. `rag_hit` on one of only three graded queries could pass on a chunk about
nothing. It is now `incidents rose to 233 in 2024` (3 chunks) plus `56.4% increase` (5).

**For the current-events half of a hybrid query, use `gold_external_facts`.** A needle must
be findable in the corpus, so a question that asks for reports *and* recent news could only
ever be graded on half its answer. Research the fact once, write it down, and it joins the
judge's REFERENCE — the judge grades on meaning and never touches the corpus, so a researched
fact works as well as a mined one.

```jsonc
{
  "id": "complex-semis-plus-current-controls",
  "gold_needles": ["USD 975 billion"],                      // corpus: rag_hit + reference
  "gold_external_facts": ["On 14 January 2026 the U.S. ..."] // reference only
}
```

Keep them separate: as `gold_needles` they would fail the corpus check and could never match
`rag_hit`, which reads retrieved chunk **text** (`web_search` returns `{source, title}` with
no page content). Two rules no tool can enforce — the **fact** must be historical, or the
reference acquires an expiry date; and the **question** must be time-anchored, because "last
week" is ungradeable however the fact was sourced.

**Do not force a needle.** `retrieve-healthcare-adoption` and `retrieve-agriculture-market`
are deliberately ungraded: the corpus has no crisp figure for either, and the near-misses
(a KPMG "keeping pace with AI development" stat, an India-specific agritech number) answer a
different question than the one asked. An ungraded query is visible; a wrong needle is not.

## Cost controls

Four flags, in the order they apply. All are recorded under `subset` in the run config, so a
narrowed run can never be mistaken for a baseline.

| flag | effect | typo behaviour |
|---|---|---|
| `--tier simple,retrieve` | keep only these `expected_tier` values | selects nothing → exits **before spending** |
| `--only id,id` | keep only these ids | selects nothing → exits **before spending** |
| `--exclude id,id` | drop these ids (ad-hoc; **not** for baselines) | **raises** — see below |
| `--limit N` | first N after the above | — |
| `--route-only` | route every query, answer none | — |

**`--exclude` is the one that fails loudly**, and the asymmetry is the point: a typo in
`--only` selects nothing so the run exits having spent nothing, while a typo in `--exclude`
would exclude nothing and spend *more* than you asked. The failure modes point opposite
ways, so only one of them can be allowed to pass quietly. Validation happens before any
provider is constructed.

## The quality gate

`--gate` turns the summary into a pass/fail verdict and a non-zero exit. Floors live in
`gate.py::DEFAULT_THRESHOLDS`, or in a `--thresholds` JSON file so CI pins numbers in config
rather than source. **A gated axis missing from the summary FAILS** — "no evidence" must not
read as "passed", which is the rule that separates a gate from a decoration.

| gated | floor | not gated |
|---|---|---|
| `routing_accuracy` | 0.70 | global `correctness` |
| `complex_recall` | 0.60 | `correctness_complex` |
| `groundedness` | 3.5 | `rag_hit_rate` (global and per-tier) |
| `citation` | 3.0 | |
| `correctness_retrieve` | 3.5 | |
| `max_errors` | 0 | |

**Why `correctness` is gated per tier and only on `retrieve`.** correctness is judged
*against the gold needles* — the judge rubric says explicitly that it must not be excused by
what was retrieved — so a needle the retrieval did not return forces a score of 1 whatever the
answer said. That makes the axis meaningful only where a needle reliably reaches the answer.
It does on the retrieve tier. On the complex tier, retrieval happens inside planner-written
subtasks and has never been characterised, so a complex score's *meaning* is unknown rather
than known-bad — which is a reason to withhold a floor, not to assume one.

The split is also what makes a run readable. The 2026-08-29 baseline scored **retrieve 4.000
/ complex 2.143**; the global mean of 2.917 failed a 3.5 floor the retrieve tier cleared
comfortably, and read as a regression it was not.

`groundedness` and `citation` judge the answer against whatever context it actually got, so
they mean the same thing on either tier and stay global.

**What this costs, stated plainly:** the complex path — 13 of 23 queries and most of the
spend — is currently **ungated on answer quality**. `correctness_complex` exists and is set
to `None`, so restoring it once the complex measurement is understood (P1-12) is a threshold
change, not new code.

Axes are bucketed by `expected_tier`, not `actual_tier`: the labelled tier keeps the
denominator stable across runs, and a mis-route is already caught by `routing_accuracy`.

## Routing drift alarm (`--route-only`)

`chat_kb_description` is a **routing input**: `build_route_prompt` opens with "The
knowledge base contains {kb_description}", and the router decides from that sentence
whether the corpus can answer a question — before anything is retrieved. When the string
under-sells the corpus, good single lookups escalate to the planner tier, which costs
~20x more and answers them *worse*. That is not hypothetical: it happened, it cost two
`retrieve` queries their answers (1/1 groundedness, 99s and 39s), and it survived **two
paid baseline runs** reading as a quality problem rather than a routing one. Fixed
2026-08-25 in `e253f60`.

The fix widened one config string. It did not remove the standing tax: every new *kind*
of fact the corpus gains needs someone to remember that string, and forgetting is
silent. This mode is the alarm for that.

```bash
# ~$0.01-0.11: one router call per query, no retrieval, no planning, no judge.
python benchmarks/run_agent_benchmark.py --route-only \
    --gate --thresholds benchmarks/thresholds_routing.json
```

**Why these thresholds** (`thresholds_routing.json`, which is pure JSON because
`Thresholds.from_mapping` rejects unknown keys — including a `_comment`):

- Every judge axis is explicitly `null`. `--route-only` answers nothing, so there is
  nothing to judge, and P0-4's gate **fails a gated axis the run never reported**. The
  opt-out has to be written down rather than left absent.
- `routing_accuracy: 1.0`, not a hair under it. The gate fails on `observed < floor`, and
  one mis-route out of the 20 labelled queries scores exactly **0.95** — so a 0.95 floor
  passes the single escalation this alarm exists to catch. Measured 2026-08-25: the
  widened description scores 20/20 (simple 3/3, retrieve 7/7, complex 10/10) for
  **$0.02**, so the floor has no slack by design. A flaky trip costs two cents to re-run;
  a silent one cost two paid baselines.
- `complex_recall: 1.0` guards the mirror image. A description broad enough that nothing
  ever escalates would score perfect `routing_accuracy` while quietly deleting the
  web-search tier. Optimising against one number alone is how the 2026-08-25
  investigation nearly shipped "remove the P1-10 cue", which scored a perfect 20/20 by
  deleting a working feature.

## The paid baseline recipe

Run the **whole set**, probes included:

```bash
python benchmarks/run_agent_benchmark.py \
    --grounding deterministic --label baseline \
    --out documentation/agent-baseline-<date>.json
```

All 23 queries, roughly $7. **Do not narrow a baseline** — not with `--tier`, not with
`--exclude`. A narrowed run is a diagnostic, and the gate agrees: a subset that omits the
complex tier reports `complex_recall: null`, which P0-4 fails by design.

**Why the probes stay in, despite carrying no `gold_needles`.** The first version of this
recipe excluded them, on the reasoning that they drive the full plan → web-search →
synthesis path for no judged evidence. That saves roughly **$1.20 of ~$7 (~16%)** — and
costs two things worth more than that:

- **One denominator.** `routing_accuracy` over 20 queries and `routing_accuracy` over 23 are
  different numbers wearing the same name. A baseline that omits the probes cannot be
  compared against the `--route-only` alarm that includes them, and someone will eventually
  compare them anyway.
- **The regression guard, in the run that matters.** The probes exist because the set had no
  example of the case the web-search cue defends — which is how deleting that cue once scored
  a perfect 20/20. Dropping them from the paid run puts the guard everywhere except the
  measurement people actually cite.

The honest cost of including them is **reproducibility noise**: *"What did Nvidia announce
last week?"* has an answer that changes weekly, so those three queries' latency, fan-out and
search counts drift run to run for reasons that are not about this system. That noise lands
only on three unjudged queries, and it is the cheaper of the two problems.

**Run it after any ingest that adds a new kind of report**, and after any edit to
`chat_kb_description`. Pair it with `scripts/kb_description.py`, which checks the other
direction — that every fact kind the description *claims* is actually backed by the
corpus. Between them: the tool catches over-claiming, this catches omission. Neither
replaces P1-11, which removes the guess from the decision path altogether.
