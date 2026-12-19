# Learnings — what Lacuna has taught so far, and what Phase 3 will teach

A study guide for the ideas already applied in this repo (Phases 0–2). Each topic has a plain
explanation, where it lives in the code, **three questions from this project** and **three from
outside it**. Answers sit under each question: try to answer out loud before opening them.

Numbers quoted here come from the real runs in `evals/results/`. State as of 2026-11-23.

## Map

| # | Topic | Where it lives |
|---|---|---|
| 1 | Retrieval-augmented generation: chunking, embeddings, vector search | `deepread/`, `papers/` |
| 2 | Measuring retrieval: recall@k, MRR, labels by location | `deepread/evaluate.py` |
| 3 | Eval design: leakage, baselines, small samples | `evals/e1.py`, `evals/datasets/e1/` |
| 4 | Citation graphs and snowballing | `scout/` |
| 5 | Knowledge graphs and Cypher | `graph/` |
| 6 | Structured LLM output and validation | `extract/` |
| 7 | A provider layer: fallback, rate limits, caching, cost gate | `llm/`, `ratelimit.py`, `cache.py` |
| 8 | Entity resolution | `extract/resolve.py`, `config/aliases.toml` |
| 9 | LLM-as-judge and calibration | `deepread/evaluate.py`, `evals/e3.py` |
| 10 | MCP and host-driven agents | `mcp_server/` |
| 11 | Testing live systems and reproducibility | `tests/`, `config/deepread.toml` |

Then: **[Phase 3 — what we build next and what to learn first](#phase-3--what-we-build-next-and-what-to-learn-first)**.

---

## 1. Retrieval-augmented generation (RAG)

**The idea.** A language model only knows what is in its prompt and weights. RAG fetches relevant
text at question time and puts it in the prompt. The fetch step: split documents into *chunks*,
turn each into a vector with an *embedding model* (here `bge-base`, 768 numbers), store them, and at
query time embed the question and return the nearest chunks by cosine similarity. Retrieval quality
caps answer quality: a model can't use a passage it never saw.

**Here.** 400-token chunks with 80 overlap, bge-base on the local GPU, pgvector in Postgres, exact
search (`deepread/chunk.py`, `embed.py`, `retrieve.py`); topic papers use the same model in
`paper_chunks` (`papers/chunks.py`).

**From this project**

1. Why 400-token chunks with an 80-token overlap instead of whole pages?
   <details><summary>Answer</summary>An embedding of a whole page averages many topics and dilutes the one fact you want, and the model has an input limit. Overlap makes a fact that straddles a boundary appear whole in at least one chunk. The cost is about 20% more chunks to store and search.</details>
2. bge gets an instruction prefix on queries but not on chunks. Why, and what goes wrong if both get it?
   <details><summary>Answer</summary>The model was trained as an asymmetric pair: short queries with the instruction, passages without. Prefixing passages too shifts every document vector the same way, which blurs the difference the model learned to use and lowers ranking quality.</details>
3. Deepread uses exact search with no vector index. Why is that fine here, and when would you add one?
   <details><summary>Answer</summary>With 773 chunks an exact scan takes milliseconds and is always correct. An approximate index (HNSW, IVF) trades a little recall for speed and pays off at hundreds of thousands of vectors or more.</details>

**Beyond this project**

1. When are cosine similarity and dot product the same ranking?
   <details><summary>Answer</summary>When all vectors are normalised to length 1: then dot product equals cosine. That's why we store normalised embeddings.</details>
2. Name three reasons a RAG system can answer wrongly even when the right passage was retrieved.
   <details><summary>Answer</summary>The model ignores the context and answers from memory; two retrieved passages conflict; the answer needs reasoning across several passages; the key passage sits in the middle of a long prompt where models attend less ("lost in the middle").</details>
3. Dense retrieval vs BM25: what does each do well, and what is hybrid search?
   <details><summary>Answer</summary>Dense embeddings match paraphrases and meaning; BM25 matches exact rare terms such as IDs, names and error codes. Hybrid runs both and merges the rankings, commonly with reciprocal rank fusion.</details>

---

## 2. Measuring retrieval

**The idea.** To improve retrieval you must score it without involving the language model.
*Recall@k*: did the gold passage appear in the top k? *MRR*: the average of 1/rank of the first gold
hit, which rewards ranking it higher. Gold labels must survive changes to the system under test.

**Here.** Every question has a location, not a chunk id: `paper_id`, `page`, `evidence_ref`,
`answer_span`. A hit means a retrieved chunk covers that page and span. Result: recall@5 text 0.57,
table 0.87, figure 0.80, all 0.73 (34 answerable questions).

**From this project**

1. Why label by location instead of chunk id?
   <details><summary>Answer</summary>Chunk ids change whenever chunk size, overlap or the tokenizer changes. Locations stay valid, so the same labels can compare any retrieval or chunking setup, which is the whole point of a benchmark.</details>
2. Tables score 0.87 and prose 0.57. What might explain it, and why be careful?
   <details><summary>Answer</summary>Table questions often use distinctive tokens (table names, numbers) that match closely, while prose questions paraphrase and compete with many similar passages. But each split has only about 15 questions, so a gap of this size is partly noise. Inspect per-question misses before concluding anything.</details>
3. Figure recall@5 is 0.80 but figure accuracy is 0.00. What does that tell you?
   <details><summary>Answer</summary>Retrieval found the right page, but the answer lives only in pixels and never reaches the text the model reads. Retrieval metrics can look healthy while the system is blind, which is why the eval has a mechanically checked figure split.</details>

**Beyond this project**

1. Define recall@k and MRR, and give a case where they disagree.
   <details><summary>Answer</summary>System A always puts the gold at rank 5; system B puts it at rank 1 half the time and misses otherwise. At k=5 A has recall 1.0 and B 0.5, yet B's MRR is 0.5 against A's 0.2.</details>
2. Why is precision@k a poor metric for RAG with one gold passage?
   <details><summary>Answer</summary>Its maximum is 1/k, so it falls as you retrieve more even when nothing is wrong. What matters is whether the answer is present, which is recall.</details>
3. When would you use nDCG instead?
   <details><summary>Answer</summary>When relevance is graded (highly relevant, partly relevant, irrelevant) and several documents matter. nDCG discounts gains by rank and normalises against the best possible ordering.</details>

---

## 3. Eval design: leakage, baselines, small samples

**The idea.** A number is only meaningful if the test could have failed. *Leakage* is any path by
which the answer reaches the system outside the intended route. A *baseline* shows what you'd get
for free. *Sample size* decides how much a difference means.

**Here.** E1 asks: given a plain question, how much of a recent survey's reference list does the
system find? Safeguards: the survey is excluded, nothing published after it may be retrieved, and
references after the freeze date are dropped from gold. Results: recall@200 keyword 0.036,
snowball 0.170.

**From this project**

1. Why exclude the survey and freeze the date in E1?
   <details><summary>Answer</summary>The survey's reference list is the answer key. If the survey or papers newer than it were retrievable, the system could cite them for free, and a model that remembers the survey could "find" its references from memory. Both inflate recall.</details>
2. Why drop post-freeze references from the gold set instead of keeping them?
   <details><summary>Answer</summary>Nothing can retrieve them (they were published after the cutoff), so they put a ceiling on recall for reasons unrelated to the method. The effect is uneven: 50 of 254 references for the 3D Gaussian Splatting survey but only 1 of 159 for the edge-ViT survey. The count is reported per survey so it stays visible.</details>
3. The video-survey query scored 0 for both methods. Why didn't we reword it?
   <details><summary>Answer</summary>Rewording after seeing the score is tuning on the test set; the number stops measuring anything. The failure is a real finding (plain-language queries drift). The legitimate route is a separate tuning set, or fixing the method and re-measuring on the untouched queries.</details>

**Beyond this project**

1. What is data leakage? Give two forms.
   <details><summary>Answer</summary>Information from outside the intended inputs reaches the model. Examples: test examples in the training data (train/test contamination); a feature computed from the label (target leakage); using future data to predict the past (temporal leakage).</details>
2. What makes a baseline unfair?
   <details><summary>Answer</summary>Giving it less effort, less data or worse settings than your method, or comparing on different data. A fair baseline gets the same inputs, budget and tuning effort.</details>
3. With 34 questions and 63% accuracy, roughly how wide is a 95% confidence interval?
   <details><summary>Answer</summary>Standard error = √(0.63 × 0.37 / 34) ≈ 0.083, so ±1.96 × 0.083 ≈ ±16 points. The true accuracy could plausibly be 47–79%. With the 5-question figure split it is far wider, so claims there are directional only.</details>

---

## 4. Citation graphs and snowballing

**The idea.** Papers form a graph: each reference is an edge. *Backward* snowballing follows a
paper's references; *forward* follows the papers that cite it. Starting from a few relevant
*seed* papers, the neighbourhood is rich in related work even when the wording differs.

**Here.** `scout` takes keyword-search seeds, fetches their references and citing papers, and ranks
candidates by how many seeds link to them (×3), plus log-scaled citations (×0.5) and recency.
Snowballing found 2.2× more of a survey's references than keyword search at k=50, 3.2× at k=100
and 4.7× at k=200.

**From this project**

1. Why does snowballing beat keyword search at recovering a survey's references?
   <details><summary>Answer</summary>Authors collect references by following citation trails, so a survey's list sits in the citation neighbourhood of the core papers. Keyword search depends on the question's wording matching titles and abstracts, and misses papers that use different terms.</details>
2. Why do ResNet, ImageNet and BERT rank high in the snowball, and what does that show?
   <details><summary>Answer</summary>Almost every paper cites them, so they link to many seeds. Link count rewards "hub" papers cited by everyone. The fix is a relevance signal or normalisation by global popularity, as in tf-idf, which Phase 2 screening is meant to measure.</details>
3. Why weight seed links ×3 and log-citations ×0.5?
   <details><summary>Answer</summary>A paper linked by several seeds is evidence of topical fit, so it should beat a famous paper linked once. Raw citation counts span five orders of magnitude and would drown everything; the logarithm compresses them. An early version used ×2 and a 50,000-citation paper outranked a three-seed paper, which a test caught.</details>

**Beyond this project**

1. What are bibliographic coupling and co-citation?
   <details><summary>Answer</summary>Coupling: two papers are related if they cite the same references (looks backward, fixed at publication). Co-citation: two papers are related if later papers cite them together (looks forward, changes over time).</details>
2. How does PageRank relate to citation counts?
   <details><summary>Answer</summary>Citation count treats every citation equally. PageRank weights a citation by the importance of the citing paper, recursively, so a citation from a landmark paper counts more.</details>
3. Why are raw citation counts biased, and how do you correct for it?
   <details><summary>Answer</summary>Older papers have had longer to accumulate citations, and fields differ in citation habits. Normalise by age and field, for example by comparing a paper to others from the same year and area.</details>

---

## 5. Knowledge graphs and Cypher

**The idea.** A *property graph* stores nodes (Paper, Author, Method) and typed edges (CITES,
EVALUATES_ON) with properties on both. Queries that follow relationships of unknown depth are
natural in a graph database and awkward in SQL. *Cypher* is Neo4j's query language.

**Here.** Neo4j holds Paper, Author, Topic and the extracted Method/Dataset/Task/Metric nodes. All
Cypher is parameterised constants in `graph/cypher.py`; writes use `MERGE`.

**From this project**

1. Why `MERGE` rather than `CREATE`?
   <details><summary>Answer</summary>`MERGE` matches an existing node or creates it, so re-running an ingest is idempotent: no duplicates. With `CREATE` every re-run would duplicate the graph. The topic re-run in testing changed nothing, which is the proof.</details>
2. Why create a `CITES` edge only when both papers are already in the graph?
   <details><summary>Answer</summary>A 30-paper topic has about 1,170 references, mostly to papers outside the set. Creating a stub node for each would blow past the free hosted tier's 200,000-node limit quickly. Outside references stay as ids in Postgres; the graph holds only papers we care about.</details>
3. Why keep both Postgres and Neo4j?
   <details><summary>Answer</summary>Postgres holds chunks, vectors, caches, usage ledgers and transactions. Neo4j holds relationships and answers multi-hop questions. They share `paper_id` and `chunk_id`, so you can jump from a graph path to the exact sentence.</details>

**Beyond this project**

1. When is a graph database worth it over relational tables?
   <details><summary>Answer</summary>When queries traverse relationships to variable depth (friends of friends, citation chains, dependency paths). In SQL those become recursive joins that get slow and unreadable. For simple lookups and aggregation, a relational database is usually better.</details>
2. What does a uniqueness constraint do in Neo4j, and why create it before bulk `MERGE`?
   <details><summary>Answer</summary>It backs the property with an index, so `MERGE` finds existing nodes fast instead of scanning, and it prevents duplicates when concurrent writers race.</details>
3. What is Cypher injection and how do parameters prevent it?
   <details><summary>Answer</summary>Building a query by pasting user text into the string lets input rewrite the query. With parameters the query text is fixed and values travel separately, so input can only ever be data. The same idea as SQL injection.</details>

---

## 6. Structured LLM output and validation

**The idea.** To use model output in code you need typed data. Two layers help: *constrained
decoding* with a JSON Schema (the provider forces valid structure) and *validation* of what comes
back (your own checks on meaning). The schema guarantees shape, not truth.

**Here.** `extract/schemas.py` defines the extraction shape. Each item carries a `chunk_id` and
confidence; items citing chunks outside the batch are dropped; invalid items are dropped and counted.

**From this project**

1. A response passed the JSON Schema but still failed validation (`dataset: ""`). Why?
   <details><summary>Answer</summary>Strict schemas can't express every rule, such as non-empty strings. Pydantic is the second layer that catches what the schema can't. Seen live: an empty dataset name failed a whole paper before we changed it.</details>
2. We validate item by item and drop bad ones. What is gained and what is the risk?
   <details><summary>Answer</summary>One bad item no longer discards the paper's other results. The risk is silent quality loss, so the count of dropped items is reported (`invalid_items`) and a spike would signal a prompt or model problem.</details>
3. Why must every extracted item cite a chunk, and where is that enforced?
   <details><summary>Answer</summary>Provenance makes every graph edge checkable against source text. It is enforced in code, not by asking nicely: `filter_citations` drops items citing anything outside the batch, and host extractions are rejected whole if they cite an unserved chunk.</details>

**Beyond this project**

1. Constrained decoding vs "please answer in JSON" in the prompt: what's the difference?
   <details><summary>Answer</summary>Constrained decoding restricts which tokens can be generated, so output always parses. Prompt-only JSON usually works but can add prose, trailing commas or truncated output, so you need retries and repair.</details>
2. What are reasoning tokens, and how can they cause a request to fail?
   <details><summary>Answer</summary>Some models "think" before answering and bill those tokens against `max_tokens`. If thinking uses the budget, the visible answer is cut off or never starts. We hit this with a gpt-oss model and raised the cap.</details>
3. Does temperature 0 make outputs deterministic?
   <details><summary>Answer</summary>No. Batching, floating-point non-associativity on GPUs and provider-side model updates can still change outputs. It reduces variance; it doesn't remove it, so cache results you need to reproduce.</details>

---

## 7. A provider layer: fallback, rate limits, caching, cost gate

**The idea.** Free LLM APIs differ in limits, failures and model names. One interface in front of
several providers lets the rest of the code ignore that. Policies such as "never spend money" must
be enforced where they can't be skipped.

**Here.** `lacuna.llm.complete_json` tries a chain (Gemini → Groq → …), caches every response,
tracks per-provider daily counters, and raises `SpendStageError` for any paid provider while
`SPEND_STAGE < 2`.

**From this project**

1. Why does the spend gate run before the cache and check every spec in the chain?
   <details><summary>Answer</summary>A paid provider placed behind a free one would be reached the moment the free one failed. Checking up front makes the mistake fail immediately and loudly, not at 3 a.m. when a quota runs out.</details>
2. Why enforce limits in code rather than in the prompt?
   <details><summary>Answer</summary>A prompt is a request the model may ignore; code is a guarantee. Rate limits, budgets, citation rules and paper caps are all code for that reason.</details>
3. Why date usage counters by each provider's own reset time?
   <details><summary>Answer</summary>OpenAlex resets at midnight UTC and Google at midnight Pacific. Counters dated in Pakistan time (UTC+5) reset hours early, which could let a run overspend a real daily quota. We found and fixed this, and merged six misdated rows.</details>

**Beyond this project**

1. Token bucket vs fixed-window rate limiting?
   <details><summary>Answer</summary>A fixed window counts requests per interval and allows a burst at each boundary (double the rate across a window edge). A token bucket refills continuously and allows controlled bursts up to its capacity, smoothing traffic.</details>
2. What is exponential backoff with jitter, and why add jitter?
   <details><summary>Answer</summary>After a failure, wait 1s, 2s, 4s and so on before retrying. Jitter adds randomness so many clients that failed together don't all retry at the same instant (a thundering herd).</details>
3. What belongs in an LLM response cache key, and what must stay out?
   <details><summary>Answer</summary>Everything that changes the output: provider, model, prompt, schema, temperature and token limit. Secrets such as API keys stay out, so adding or rotating a key doesn't invalidate the cache or leak into storage.</details>

---

## 8. Entity resolution

**The idea.** "ViT", "Vision Transformer" and "ViT-B/16" should be one node, or the graph
fragments and every count is wrong. Resolution maps surface forms to canonical entities.

**Here.** `extract/resolve.py` runs a cascade: alias table, exact normalised match, then embedding
similarity above 0.90, else create. Methods are split into family and variant ("ViT-B/16" → ViT +
B/16); datasets are never split.

**From this project**

1. Why split variants for methods but not datasets?
   <details><summary>Answer</summary>"ViT-B/16" is one architecture at one size, so grouping by family is useful. "CIFAR-100" and "CIFAR-10" are different datasets; stripping the suffix would merge two things with different results.</details>
2. Why that order: aliases, exact match, similarity last?
   <details><summary>Answer</summary>Cheap, precise methods run first and fuzzy matching last, because a wrong merge silently corrupts the graph while a missed merge only leaves a duplicate. Precision matters more than recall here.</details>
3. "image classification tasks" didn't merge with "image classification" at 0.90. How would you choose a better threshold?
   <details><summary>Answer</summary>Label a set of name pairs as same or different, then sweep the threshold and pick the point with acceptable precision on the tuning half only. We left it untuned until E3 labels exist, so it isn't fitted to the test set.</details>

**Beyond this project**

1. Which error is worse in a knowledge graph, a false merge or a missed merge?
   <details><summary>Answer</summary>Usually the false merge: it combines evidence from different things and is hard to detect and undo. A missed merge leaves duplicates, which are visible and fixable by adding an alias.</details>
2. Edit distance vs embedding similarity for matching names?
   <details><summary>Answer</summary>Edit distance catches typos and spelling variants but not synonyms. Embeddings catch meaning ("automobile"/"car") but can wrongly join related-but-different names. Pipelines usually combine both.</details>
3. What is blocking in record linkage?
   <details><summary>Answer</summary>Comparing every pair of records is O(n²). Blocking groups records by a cheap key (first letters, type, a hash bucket) and only compares within groups, keeping the cost manageable.</details>

---

## 9. LLM-as-judge and calibration

**The idea.** For free-text answers, a second model grades the first. This scales, but the judge
has biases and its agreement with humans must be measured before its scores mean anything.

**Here.** Deepread judges faithfulness (is every claim supported by the retrieved text?) with a
different model from the generator. `spotcheck` samples 15 judgements for hand-labelling and
`agreement` computes how often the judge matches you.

**From this project**

1. Faithfulness reads 1.00. Why not trust it?
   <details><summary>Answer</summary>The judge has never been compared with a human, so a lenient judge would also report 1.00. A perfect score from an uncalibrated judge is a reason to inspect it, not to celebrate.</details>
2. Why use a different model as judge from the generator?
   <details><summary>Answer</summary>Models tend to rate their own style and content higher (self-preference bias). A different vendor reduces that.</details>
3. Which questions in this project are scored without any judge, and why?
   <details><summary>Answer</summary>Numeric and short-span answers use deterministic matching (first number, or contains the gold string). Deterministic scoring is cheaper, repeatable and unbiased, so a judge is used only for free-text answers.</details>

**Beyond this project**

1. What is Cohen's kappa and why prefer it to raw agreement?
   <details><summary>Answer</summary>κ = (observed agreement − chance agreement) / (1 − chance agreement). If 90% of items are "supported", a judge that always says "supported" gets 90% raw agreement but κ near 0. Kappa corrects for that.</details>
2. Name three known biases of LLM judges.
   <details><summary>Answer</summary>Position bias (preferring the first or last option), verbosity bias (preferring longer answers), and self-preference bias (favouring its own model family's output).</details>
3. When should you use a deterministic metric over a judge?
   <details><summary>Answer</summary>Whenever the answer has a checkable form: a number, an id, a label, exact code output. Reserve judges for open-ended text where no rule can decide correctness.</details>

---

## 10. MCP and host-driven agents

**The idea.** The *Model Context Protocol* lets an AI app (the *host*, e.g. Claude Code) call
tools served by another program. Lacuna runs in two modes: in **Mode A** the host does the
planning and writing and Lacuna is the toolbox; in **Mode B** Lacuna's own agents call free LLMs.
Mode A costs the project nothing because the user's own subscription pays for the reasoning.

**Here.** `mcp_server/` exposes 10 tools and 3 workflow prompts over stdio. `.mcp.json` lets
Claude Code launch it.

**From this project**

1. Why does a stdio MCP server never print to stdout?
   <details><summary>Answer</summary>On stdio, stdout *is* the protocol channel carrying JSON-RPC messages. A stray `print` or progress bar corrupts the stream and the client fails. Logs go to stderr, and a test asserts stdout is empty.</details>
2. How does the server stop a host from citing a chunk it never read?
   <details><summary>Answer</summary>Each chunk handed out is recorded in `served_chunks` for the session. `save_extraction` checks every cited chunk id against that table and rejects the whole submission if one wasn't served or belongs to another paper. We saw it reject a fake id live.</details>
3. What does "ask the user before approving full text" rely on, and what is the real gate?
   <details><summary>Answer</summary>The tool description tells the host to ask, which is only a request. The code-level gate is that `fetch_fulltext` refuses papers not marked approved. A description can be ignored; code can't.</details>

**Beyond this project**

1. What are MCP tools, resources and prompts?
   <details><summary>Answer</summary>Tools are actions the model can call; resources are readable data the host can attach; prompts are reusable templates a user can invoke. Tools are model-controlled, prompts user-controlled, resources application-controlled.</details>
2. stdio vs streamable HTTP transport: when each?
   <details><summary>Answer</summary>stdio launches the server as a local subprocess; it's simple and private to one machine. Streamable HTTP serves many remote clients and needs authentication, typically OAuth, which is why Lacuna's deployment phase adds it.</details>
3. Why treat tool output as untrusted input?
   <details><summary>Answer</summary>Text returned by a tool (a web page, a paper abstract) can contain instructions aimed at the model (prompt injection). The host should treat it as data to read, not commands to follow, and sensitive tools need approval.</details>

---

## 11. Testing live systems and reproducibility

**The idea.** Unit tests with fakes are fast and run anywhere but only prove your code matches
your *assumptions* about the outside world. Live runs test the assumptions. Reproducibility means
that a number can be regenerated and compared later.

**Here.** 190 tests run with no network; tests that need services carry a `live` marker and skip
themselves if the service is absent. The deepread generator, prompt and chunking config are frozen
and hashed into each result's filename.

**From this project**

1. What do unit tests with a fake LLM not prove?
   <details><summary>Answer</summary>That real providers behave as the fake does: their limits, error shapes, token accounting and outages. Live runs found a quota-clock bug, Groq skipping oversize batches, a model exhausting its token cap, and an empty-string item, none of which the fakes could expose.</details>
2. Why freeze the generator and hash configs into result filenames?
   <details><summary>Answer</summary>Phases are compared by changing only retrieval. If the generator or prompt drifted between runs, a score change could come from either. The hash makes a changed setup a different result file instead of silently overwriting.</details>
3. Why re-run the throughput benchmark after fixing the metric?
   <details><summary>Answer</summary>The first version counted calls skipped by our own limiter as model failures, making Groq look 50% valid when it was 100%. A measurement that blames the wrong component is worse than none; the corrected one separates plumbing from model quality.</details>

**Beyond this project**

1. Mock, stub and fake: what's the difference?
   <details><summary>Answer</summary>A stub returns canned answers; a mock also verifies how it was called; a fake is a simplified working implementation (for example an in-memory database).</details>
2. What is idempotency and how do you test it?
   <details><summary>Answer</summary>An operation is idempotent if doing it twice leaves the same state as once. Test by running it twice and asserting state is unchanged, as we did with graph upserts.</details>
3. What makes a test flaky, and how do you handle it?
   <details><summary>Answer</summary>Dependence on time, randomness, network, ordering or shared state. Fix the cause: inject clocks and seeds, isolate state, fake the network. Retrying hides the problem.</details>

---

## Phase 3 — what we build next, and what to learn first

Goal (blueprint section 13): **evidence-backed research gaps**, a router that sends each question to
the right engine, and the first end-to-end multi-hop evals. Two prerequisites sit with you: approve
the MCP server in Claude Code and run a real topic, and hand-label the 24 E3 templates so extraction
gets a real F1.

### 3a. Close E3: tune and report honestly

**We'll do.** Run `lacuna evals e3 --split tuning` to tune the resolver threshold and extraction
prompt, then `--split reporting` **once** for the number.
**Learn first.** Precision, recall and F1; micro vs macro averaging; the discipline of tuning only
on the tuning half.

- *Project:* why is the reporting split touched only once?
  <details><summary>Answer</summary>Every look at it and adjustment afterwards makes it a second tuning set. Used once, it estimates how the system does on data it wasn't fitted to.</details>
- *Outside:* when does micro-F1 differ a lot from macro-F1?
  <details><summary>Answer</summary>When classes are imbalanced. Micro pools all decisions so frequent types dominate; macro averages per-type scores so rare types count equally.</details>

### 3b. Gap detection as deterministic graph queries

**We'll do.** Four detectors: *coverage* (popular methods × popular datasets with no
`EVALUATES_ON` link), *unaddressed limitation*, *conflicting results* (same method/dataset/metric
with far-apart values), *emerging combination*. Score by popularity × recency × evidence strength,
then run one counter-evidence search per gap and mark `possibly_filled` if found.
**Learn first.** Reasoning from absence ("no edge" can mean "not studied" or "not extracted");
why extraction recall bounds gap quality; Cypher patterns for set difference and aggregation.

- *Project:* if extraction misses 30% of dataset mentions, what happens to the coverage gaps?
  <details><summary>Answer</summary>Many "gaps" are really extraction misses: absence in the graph isn't absence in the literature. That's why E3 recall matters and why the counter-evidence search exists.</details>
- *Outside:* "absence of evidence is not evidence of absence": when is it still informative?
  <details><summary>Answer</summary>When you would expect to see the evidence if it existed, i.e. a thorough search with high recall. A well-measured miss is informative; a sloppy one isn't.</details>

### 3c. E2: validating gaps with a temporal holdout

**We'll do.** Freeze the corpus at date T, compute the top-N gaps, and measure the fraction later
filled by new papers, against a baseline of random empty cells matched on popularity.
**Learn first.** Matched-control baselines; defining "filled" before looking; confidence intervals
for proportions; why graph-only (no LLM) makes this eval free and leak-proof.

- *Project:* why must the random baseline match the gaps on popularity?
  <details><summary>Answer</summary>Popular combinations get filled more often anyway. If your gaps are all popular and the random cells aren't, a higher fill rate would measure popularity, not gap quality.</details>
- *Outside:* what is a hold-out and why must it be separated by time here, not at random?
  <details><summary>Answer</summary>A hold-out is data not used to build the thing being tested. For predicting the future, a random split lets future information leak into the past; a time split mimics real use.</details>

### 3d. A rule-based router and parameterised Cypher templates

**We'll do.** Route each question to `graph`, `vector`, `deep_read` or `both` by keywords and
detected entities, with no LLM. Graph questions use fixed Cypher templates; the model only fills
parameters. An LLM router becomes a later option measured against these rules.
**Learn first.** Intent classification; why generated queries are risky; template + slot filling.

- *Project:* why must the model never write the Cypher itself?
  <details><summary>Answer</summary>Generated queries can be wrong, expensive, or destructive, and are hard to test. Fixed templates are reviewed once, parameterised and safe; only values vary.</details>
- *Outside:* what's the cost of a router that is wrong 10% of the time?
  <details><summary>Answer</summary>Every misrouted question gets the wrong engine's answer or a wrong "not found". The total error is the router's error compounded with each engine's, so route accuracy is its own metric.</details>

### 3e. E5: multi-hop questions, and deep-read integration

**We'll do.** 50–100 questions that need one, two or three hops ("which methods were evaluated on
COCO and ADE20K?"), scored by evidence recall and accuracy, graph vs vector-only. Link topic
papers to the deepread module for table and figure questions.
**Learn first.** Multi-hop retrieval; GraphRAG vs plain RAG; why vector search struggles with
questions that join facts from different papers. The figure gap (accuracy 0.00) feeds the next
step: captioning figures with a vision model so plots become retrievable text.

- *Project:* why will a vector-only baseline likely fail the 3-hop questions?
  <details><summary>Answer</summary>Similarity search returns passages close to the question's words; a 3-hop answer needs facts spread across papers that never appear together. A graph can join them explicitly.</details>
- *Outside:* what is a vision-language model and how does captioning make a figure searchable?
  <details><summary>Answer</summary>A model that reads images and text. Captioning turns a chart into a text description (axes, series, values), which can then be chunked, embedded and retrieved like any prose.</details>

### After Phase 3

If both Stage 2 triggers hold (real personal use, then external users), paid models are added behind
the same interface and the free-vs-paid table is published. Until then everything stays at $0.
