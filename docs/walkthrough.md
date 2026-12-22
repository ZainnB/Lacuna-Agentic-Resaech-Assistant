# Walkthrough: from where we are to the end of Phase 2

What's left in Phase 2 is your work: judge a real scout run, hand-label the E3 papers, then tune and
report extraction quality. This page takes you through it in order. Status lives in
[plan.md](plan.md); the ideas behind each step are in [learnings.md](learnings.md).

| step | what | time | closes |
|---|---|---|---|
| 0 | Set up the machine you're on | 10 min | |
| 1 | Judge a scout run | 20 min | Phase 2 personal-MVP check |
| 2 | Hand-label the 24 E3 papers | about 1 h | |
| 3 | Tune on the tuning half, report once | 1–2 h | Phase 2 |

---

## 0. Set up the machine you're on

### On the Mac

The Mac already has its databases and `data/`, so nothing needs restoring.

```bash
# The Mac still has the pre-transfer copies of README.md and docs/learnings.md uncommitted.
# The repo now holds the newer versions, so drop the local ones before pulling.
git checkout -- README.md && rm -f docs/learnings.md
git pull
uv sync --extra dev
docker compose up -d --wait          # start OrbStack / Docker first
uv run lacuna db status              # papers 51 or more
uv run lacuna graph stats
uv run pytest -q                     # all pass; the live tests run too while Docker is up
```

### On Windows

This is already done: databases restored, `.venv` rebuilt on Python 3.12, 190 tests passing.
Before each session, start Docker Desktop, then run `docker compose up -d --wait`.

Two Windows notes:

- `make` isn't installed, so run the commands from the `Makefile` directly (`uv run pytest -q`, etc.).
- A different project (`multi-tenant-ai-intelligence`) also uses port 5433. Keep it stopped while you
  work on Lacuna.

### Both machines

- **The databases don't sync through git.** A topic scouted on Windows exists only in the Windows
  Postgres. To have it on the Mac, re-run the same scout there. It costs a few cents of the free
  OpenAlex quota.
- **MCP:** open Claude Code in the repo with Docker running, run `/mcp` and approve `lacuna`. If it
  times out, start Claude Code with `MCP_TIMEOUT=120000`. On Windows, set it in PowerShell with
  `$env:MCP_TIMEOUT=120000`.

---

## 1. Judge a scout run

E1 gives the formal recall number. This step is different: it asks whether the tool is useful *to
you* on a question you care about. It's a sample of one, so write down what you see rather than
treating it as a score.

### 1.1 Write a must-have list, before looking at the results

Write 10–15 papers you'd expect any decent answer to include. Do this **first**. If you look at the
results before writing the list, you'll write a list that matches them. If you don't know the field
well enough, take the list from a recent survey's related-work section.

### 1.2 Look at the full ranked list, with how each paper got in

The quickest view is the inspector: run `uv run lacuna ui` and open the **Ranked papers** tab.
Without it: Claude's summary groups the papers, but you need every paper in rank order. Put your topic id in this
query (it is printed by scout and named in Claude's summary):

```bash
docker compose exec db psql -U lacuna -d lacuna -c "
  SELECT tp.rank, tp.role, p.year, left(p.title, 70) AS title
  FROM topic_papers tp JOIN papers p USING (paper_id)
  WHERE tp.topic_id = 't_7905faf69b' ORDER BY tp.rank;"
```

`role` says how each paper got in:

- `seed`: keyword search found it.
- `snowball_ref`: a seed cites it.
- `snowball_cite`: it cites a seed.

### 1.3 Mark each paper

| mark | meaning |
|---|---|
| **2 — on topic** | you would read and cite it for this question |
| **1 — background** | useful context (a survey, or the base model it all builds on) but not the answer |
| **0 — off topic** | wrong field or wrong problem, or a famous paper with nothing to do with this question |

### 1.4 Compute four numbers

- **Precision@10** = papers marked 2 among the top 10, divided by 10. This is what you see first.
- **Precision@all** = papers marked 2, divided by all papers in the set.
- **Must-have recall** = must-haves found, divided by the size of your list.
- **First off-topic rank** = the rank of the first paper marked 0. Lower is worse.

### 1.5 Explain every miss and every 0

Each miss or 0 has a cause, and the cause tells you which part of the pipeline to fix.

| what you see | likely cause | what would fix it |
|---|---|---|
| a `seed` paper is off topic | the query drifted, or the question mixed two topics | query planning (Phase 2 candidate 1 in plan.md) |
| a classic (ImageNet, ResNet, BERT) ranks high, role `snowball_ref` | a hub paper that everything cites | relevance screening, or down-weighting hub papers |
| recent must-haves missing | the snowball only goes one hop and follows older citations | better seeds, or a recency boost |
| a must-have missing everywhere | none of the seeds is linked to it | a narrower re-scout |

### 1.6 Write it down

Add a dated entry to [learnings.md](learnings.md), or to a notes file of your own, with the
question, the topic id, the four numbers and the main causes. When query planning or screening is
built, re-run the same question and compare.

### Example: your run on 2026-12-18

The question was "efficient vision transformers for vision or image-word pairs", topic `t_7905faf69b`.

- **Must-have list** (written after the run, so it's biased toward what was missing): DynamicViT,
  ToMe, EViT, MobileViT, EfficientViT, LeViT, Swin, DeiT, CLIP, BLIP-2, LiT, FLIP.
  Found: Swin, DeiT and CLIP, so **must-have recall = 3/12 = 0.25**.
- **Example marks:**

  | paper | mark | why |
  |---|---|---|
  | Long-Short Transformer | 2 | efficient attention for vision |
  | Swin Transformer | 2 | the efficient hierarchical ViT |
  | CLIP | 2 | the image-text half of the question |
  | a broad ViT survey | 1 | background |
  | ImageNet | 0 | a hub dataset, not about efficiency |
  | LViT (medical) | 0 | wrong field |

- **Causes:**
  - About a third of the set is off topic, mostly hub classics (BERT, ResNet, COCO). That's the same
    failure E1 found.
  - The recent efficiency papers are missing because the one-hop snowball leans toward older
    citations.
  - The question combined two topics ("efficient ViTs" and "image-text models"). Asking them
    separately would give cleaner seeds.
- **Conclusion:** usable for orientation, not yet for a literature review. This supports building
  query planning and relevance screening next.

To finish this step, approve full text for the on-topic papers. Claude offered to do that for 13 of
them. Then run the `deep_read` prompt on one of them, to see an extraction with citations end to end.

---

## 2. Hand-label the E3 papers

The labels are the golden set: the right answers that extraction is scored against. **You write
them; a model never does.** If a model wrote them, the eval would only measure agreement between two
models. The full rules are in [evals/datasets/e3/README.md](../evals/datasets/e3/README.md).

### 2.1 For each file in `evals/datasets/e3/todo/`

1. Read the `abstract` **only**. Don't add what you know about the paper.
2. Underline every name in it, then sort each name into one of four lists:
   - **methods**: named models, architectures or techniques. "A neural network" doesn't count.
   - **datasets**: named datasets only. "A large image collection" doesn't count.
   - **tasks**: the problem being solved ("object detection").
   - **metrics**: named measures ("mAP", "BLEU"). A bare number like "45" doesn't count.
3. Use the base name for variants (ViT-B/16 → `ViT`), and write each thing once, in the form the
   text uses.
4. If you're unsure about an item, leave it out and say why in `notes`.
5. Fill in `labeller` (your initials) and `labelled_on` (the date), and keep `scope: "abstract"`.
6. Create `evals/datasets/e3/labels/` if it doesn't exist, and move the file there.

### 2.2 Example: YOLO (`W1483870316`)

> "We present **YOLO**, a new approach to **object detection**. … A smaller version of the network,
> **Fast YOLO**, processes 155 frames per second while still achieving double the **mAP** of other
> real-time detectors. … It outperforms other detection methods, including **DPM** and **R-CNN** …"

```json
"labeller": "<your initials>",
"labelled_on": "2026-12-18",
"scope": "abstract",
"methods": ["YOLO", "DPM", "R-CNN"],
"datasets": [],
"tasks": ["object detection"],
"metrics": ["mAP"],
"notes": "Fast YOLO treated as a variant of YOLO. 'frames per second' left out: a speed figure, not a named metric."
```

Some decisions here:

- **No datasets.** The abstract mentions "artwork" but names no dataset.
- **"A single neural network" is not a method.** It's a generic description, not a name.
- **Fast YOLO** and **frames per second** are judgment calls. Whatever you decide, decide it the same
  way in every file and note it.

### 2.3 Pace and consistency

Expect 2–3 minutes a paper. Label in two sittings rather than one, and keep a short list of your
judgment calls ("speed isn't a metric", "size variants collapse to the base name") so that file 24
follows the same rules as file 1.

---

## 3. Tune on the tuning half, report once

`split.json` divides the 24 papers into 12 **tuning** and 12 **reporting** papers. The split is fixed.

### 3.1 Score the tuning half

```bash
uv run lacuna evals e3 --split tuning
```

This writes a table to `evals/results/e3_*.md`:

- `tp`: names both you and the extractor found.
- `fp`: names the extractor found that you didn't label. These lower **precision**.
- `fn`: names you labelled that the extractor missed. These lower **recall**.
- `F1` balances the two.

### 3.2 See what went wrong, paper by paper

The `per_paper` list in the matching `.json` file shows which papers scored worst. For one of those,
`uv run lacuna graph paper <paper_id>` shows what was extracted. Compare it with your label file and
sort each error into one of these:

| error | example | what to change |
|---|---|---|
| right name, wrong type | BERT filed as a dataset | the extraction prompt (`extract/prompts.py`) |
| two names for one thing | "ImageNet-1k" and "ILSVRC-2012" not merged | add an alias in `config/aliases.toml` |
| two things wrongly merged | CIFAR-10 merged with CIFAR-100 | raise the similarity threshold (0.90 now) |
| a generic phrase extracted | "our approach" as a method | the extraction prompt |

Make one change, re-run the tuning split, and keep the change only if F1 goes up. Record each change
you keep in [decisions.md](decisions.md).

### 3.3 Report once

When the tuning numbers stop improving:

```bash
uv run lacuna evals e3 --split reporting
```

Run it **once**. That is the number you quote in the README. If you tune again after seeing it, the
reporting half becomes a second tuning set and the number stops meaning anything.

### 3.4 Close Phase 2

1. Put the E3 table in the README under Results.
2. Tick the E3 line in plan.md.
3. Phase 3 starts: gap detection and E2. The learning order for Phase 3 is at the end of
   [learnings.md](learnings.md).
