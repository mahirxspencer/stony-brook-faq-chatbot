# Stony Brook FAQ Chatbot

A retrieval-based chatbot over Stony Brook FAQ pages. It never invents an
answer: it embeds every FAQ question, matches the user's question by cosine
similarity, and either returns the stored answer with its sources or refuses
when nothing is close enough.

**Live:** <https://stony-brook-faq-chatbot-3m8xqfgzuof4txdvf4sxwb.streamlit.app/>
on Streamlit Community Cloud's free tier. Checked on that origin: the 741 FAQs
and the cross-encoder load, "How much does it cost to apply?" returns the
$100/$25 fee with its SPD program label, and "How do I appeal a grade?"
abstains without a Sources block.

## How it works

```
stony_brook_faqs.json ──load──▶ faq_core.FaqDataset ──embed──▶ .embedding_cache/*.npz
                                                                    │
user question ──embed──▶ cosine similarity ──▶ best match + score ──┴──▶ answer or abstain
```

- `faq_core.py` — pure logic: loading/normalizing, embeddings, retrieval, the
  answer/abstain decision. No Streamlit, and no torch unless the model is loaded.
- `app.py` — the Streamlit view only (layout, session state, error presentation).
- `ingest.py` — scraper that turns FAQ pages into the JSON knowledge base.
- `eval_retrieval.py` — measures retrieval quality and calibrates the threshold.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
```

Requires Python 3.11+. The first run downloads the `all-MiniLM-L6-v2` model
(~90 MB) and caches it in `~/.cache/huggingface`. Embeddings are then cached in
`.embedding_cache/`, so later starts skip encoding entirely.

## Run

```bash
streamlit run app.py
```

Related questions only appear when they would themselves clear the bar for an
answer, so the expander cannot suggest a question the bot would refuse. The
checkbox hides them; it does not change what is stored.

Sidebar controls: minimum confidence, related questions, **Reload FAQ data**
(clears the cache after you edit the JSON), and **Start a new chat**. The sidebar
also reports when the corpus was last refreshed and says so plainly once it is
older than `STALE_AFTER_DAYS` (180), because answers are verbatim scraped text
and a stale knowledge base is a wrong one that otherwise looks identical to a
fresh one. That date comes from the `stony_brook_faqs.date` sidecar, not from the
JSON's modification time: a container or a fresh clone rewrites mtimes, which would
otherwise report every deploy as a refresh. `ingest.py` writes the sidecar only
after a clean run, one where every page fetched and yielded entries. `--replace`
writes nothing at all when a page fails, because rebuilding around a hole would
delete that page's entries. A merge run still writes what it got (it only adds),
but leaves the date alone: a corpus that missed a page must not describe itself as
refreshed. A dead URL therefore holds the date back until it is removed from
`sources.txt`, and the run says so on stderr. When no sidecar exists at all, the
caption says the date is the file's own rather than a scrape.

On the narrow markdown escaping in the UI: scraped answers are untrusted text,
so they are rendered escaped. That deliberately prevents injected links,
images and tracking pixels at the cost of not rendering markdown emphasis that
a source page might have contained.

## Knowledge base format

```json
[
  {
    "prompt": "How do I apply?",
    "answer": "Applications must be submitted online.",
    "urls": ["https://example.edu/apply"],
    "source_url": "https://example.edu/faq"
  }
]
```

`normalize_entry` also accepts the legacy `Prompt` / `Answer` / `question` /
`url` keys. Only absolute `http(s)` URLs are kept; `null`, blank, relative and
`javascript:` values are dropped rather than rendered as a literal `"None"`
link. Entries without a question or an answer are skipped, and the sidebar
reports how many were skipped so a broken scrape cannot look like a small one.

## Refresh the data

```bash
python ingest.py --from-file sources.txt --replace
python ingest.py --url https://www.stonybrook.edu/... --dry-run   # report only
```

`sources.txt` lists the indexed pages, one per line as `URL | program label`
(`#` comments allowed, the label is optional but every current line has one —
see *Program labels*). `--replace` rebuilds the file from those pages, so a page
that disappears from the site drops its entries; without it, new entries are
merged in and de-duplicated on the question text.

The list is curated, not exhaustive: `https://www.stonybrook.edu/sitemap.xml`
holds ~9,800 URLs and ~90 of them are FAQ pages, but the employee and
administrative ones (travel cards, procurement, research security, grants)
parse just as well. Including them would swamp the corpus with questions no
student asks and measurably hurt retrieval on the ones they do, so
`sources.txt` keeps student-facing pages only. Some listed pages are already
dead (`/business/graduate/faqs.html` returns 404).

Five strategies are tried per page, in this order, and the CLI reports which
one matched:

| strategy | markup |
|---|---|
| `json-ld` | `application/ld+json` `FAQPage` |
| `accordion-item` | an item container whose heading and panel are paired structurally |
| `accordion` | a toggle button plus the panel its `aria-controls`/`data-bs-target` names |
| `headings` | a `<h3>…?</h3>` followed by its paragraphs |
| `definition-list` | `<dl><dt>/<dd>` |

`accordion-item` exists because panel ids repeat on real pages: the same id is
reused for each section, and a global id lookup then attaches a question to
another section's answer. That bug shipped one wrong answer (an employee
mobility question answered with unrelated text about Universal Design for
Learning) before it was caught; `tests/test_ingest_html.py` now covers both the
duplicate-id and the heading-plus-panel shapes.

A page that yields nothing is reported as `[warn]` and makes the command exit
non-zero, so a silently broken scrape can't look like a small one. It counts the
same as a page that would not fetch: `--replace` skips the write entirely, a merge
writes the entries but keeps the old corpus date. Only a run that covered every
listed page is allowed to claim a refresh.

## Calibrate the confidence threshold

```bash
python eval_retrieval.py
```

`eval_set.json` holds in-scope questions (with the FAQ each must retrieve) and
out-of-scope questions (which must be refused). The output reports recall@1,
MRR and a threshold sweep, so `DEFAULT_THRESHOLD` is a measured choice rather
than a guess. Add questions to `eval_set.json` whenever you add FAQs.

Current state — the pipeline the app ships (program labels embedded, cross-encoder
rerank, label bonus), 51 paraphrases and 12 out-of-scope questions, 741-entry
corpus from 45 pages:

```
recall@1: 0.961   MRR: 0.973

threshold  answered  correct  false_answers  decision_accuracy
     0.40        50       48              7              0.841
     0.45        50       48              6              0.857
     0.50        50       48              4              0.889   <- default
     0.55        47       45              2              0.873
     0.60        43       42              1              0.841
     0.70        36       36              0              0.762
```

The threshold is calibrated for *that* configuration, so plain
`python eval_retrieval.py` (embedding-only) reports different numbers — 0.922
recall@1 with an optimum at 0.60 — and `python eval_retrieval.py --rerank`
reproduces the table above.

## Program labels

Each line of `sources.txt` is `URL | program label`, and the label is stored on
every entry the page yields:

```
https://www.stonybrook.edu/commcms/spd/admissions/faq.php | School of Professional Development (SPD) admissions
https://www.stonybrook.edu/biochem/education/biochem-masters/masters-faqs.html | Biochemistry and Cell Biology MS program
```

Both programs ask "When is the application deadline?". Without labels the
embedding picks the Biochemistry copy for an SPD question, which is a wrong
answer with a confident score — the failure this section exists to fix.

Labels are used three ways:

1. **Embedded**: `embed_text` prepends the label, so `"SPD application deadlines"`
   has something to match against the SPD page.
2. **Reranked**: a shared content word between question and label adds a fixed
   bonus (2.0) to the cross-encoder score. Stable across 1.0–3.0, so it is not a
   knife-edge constant.
3. **Displayed**: related questions in the UI show their program
   (`… — Meal plans`), so a near-duplicate is never ambiguous to the reader.

Labels alone are not a win: with labelled embeddings and *no* reranker,
recall@1 drops to 0.863, because the prefix dilutes bare-question cosine. The
combination is what works — labels widen the candidate set, the reranker orders
it, and the bonus settles program ties.

The one thing labels cannot do is stay correct by themselves: a page whose topic
changes needs its label edited by hand. They live in `sources.txt` next to the
URL precisely so that reviewing them is part of reviewing the corpus.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
mypy
```

The suite is hermetic: the embedding model is the only network/hardware
boundary and tests replace it with a deterministic fake embedder, so everything
runs offline in seconds — including the Streamlit UI tests, which use
`streamlit.testing.v1.AppTest` to execute the real `app.py` in-process.

`requirements-dev.txt` therefore omits torch on purpose; CI installs only that
file.

## Deploy

This is a Streamlit app plus two model downloads (~180 MB: MiniLM and the
cross-encoder), so allow about 1 GB of RAM. A `Dockerfile` exists that would bake
both models in at build time, so a container's first question would not be a
cold download — but it has **not been built on this machine** (Docker is not
installed here). Treat it as reviewed by hand rather than verified, though every
command in it has been run on its own.

**Streamlit Community Cloud — the free path, and the one this project runs on:**

1. Push this repository to a public GitHub repository.
2. share.streamlit.io → New app → this repo, branch `main`, main file `app.py`.
   The app lands on `https://<name>.streamlit.app`.
3. Under *Advanced settings* pick Python 3.12 (the default) or 3.11+ — the code
   needs 3.11 or newer, and 3.10 is end-of-life.
4. The free tier is documented at 690 MB–2.7 GB of RAM and sleeps after 12 hours
   without traffic. Both models fit, but the container is ephemeral, so the
   first visit after a sleep re-downloads them (~180 MB) and takes a while. If
   it does hit the memory ceiling, add `FAQ_RERANK = "off"` to the app's
   secrets and it runs embedding-only with one model.

**Hugging Face Spaces (Docker SDK) — untested; the image below has never been
built.** It offers 16 GB of RAM instead of 2.7 GB, but Docker Spaces now require
a **PRO plan** for personal accounts, so this is the paid option:

1. Create a Space → SDK **Docker** (huggingface.co/new-space).
2. **Before pushing anything:** a Space is configured by the YAML block at the
   top of **its own** `README.md` (`sdk: docker`, `app_port: 7860`), and this
   repository's README replaces it. Copy that block to the top of `README.md`
   here (GitHub renders it as a small metadata table) and commit it, otherwise
   the Space silently stops being a Docker Space and serves nothing.
3. `git remote add space https://huggingface.co/spaces/<user>/<space>` then
   `git push space main`.
4. The Space builds `Dockerfile`, serves on 7860 and health-checks
   `/_stcore/health`.

**Anywhere with Docker — untested:** `docker build -t faq-bot . && docker run -p 7860:7860 faq-bot`.
The first build is also its first test.

Environment: `FAQ_DATA_PATH` and `FAQ_CACHE_DIR` override the corpus and the
embedding cache (the tests use them to stay off real paths), and
`FAQ_RERANK=off` drops the cross-encoder so only one model is needed.

## Why retrieval is embedding-only

`faq_core.RETRIEVAL_MODE` defaults to `embedding`. That is a measured decision,
not an assumption: the repo also ships BM25 hybrid ranking (reciprocal-rank
fusion) and campus acronym expansion, and `--compare` runs all three on the
same questions.

```
python eval_retrieval.py --compare

mode                    recall@1    MRR  best_thr  best_acc  answered@  false@
embedding                  0.922  0.951      0.60     0.841         49       5
embedding+acronyms         0.922  0.939      0.60     0.841         48       5
hybrid+acronyms            0.882  0.912      0.60     0.841         48       2
```

None of the three wins outright: all three peak at the same decision accuracy,
hybrid trades four rank-1 hits for three fewer confident wrong answers, and
acronym expansion moves nothing but the MRR. Embedding stays the default
because it ranks best with the least machinery.

Acronyms are not the problem they look like in isolation: MiniLM already puts
"SPD" near the School of Professional Development FAQ. What it cannot do by
itself is prefer the program a user named when several programs ask the same
question — that is the label bonus above, not expansion. Appending the long
form instead pulls the query toward documents that merely share those words,
and BM25 fusion loses on one-line questions, where rare-token overlap outranks
meaning.

Embedding each prompt together with its page `<title>` was measured too and
rejected: recall@1 fell to 0.902, because the titles are generic ('FAQs',
'Frequently Asked Questions') and add noise instead of program identity.

All three paths remain available for A/B work — re-run `--compare` after the
corpus grows or a reranker is added.

## Reranking (on by default in the app)

`faq_core.retrieve(..., reranker=...)` re-scores the embedding's top 20
candidates with a cross-encoder that reads the question and the candidate
together, instead of comparing two independently embedded vectors. The app
loads `cross-encoder/ms-marco-MiniLM-L-6-v2`; `FAQ_RERANK=off` skips it, and an
unavailable model degrades to embedding-only with a note in the sidebar. The
library default stays embedding-only so `import faq_core` and CI need no torch.

```bash
python eval_retrieval.py --compare --rerank                        # ranking only
python eval_retrieval.py --rerank --confidence sigmoid --thresholds 0.5 0.8 0.95
python eval_retrieval.py --compare --rerank cross-encoder/stsb-distilroberta-base --confidence raw
```

| configuration | recall@1 | MRR | best decision accuracy | wrong answers @0.60 |
|---|---|---|---|---|
| embedding (baseline) | 0.922 | 0.951 | 0.841 | 5/12 |
| embedding + acronyms | 0.922 | 0.939 | 0.841 | 5/12 |
| hybrid + acronyms | 0.882 | 0.912 | 0.841 | 2/12 |
| **ms-marco rerank, cosine confidence** | 0.922 | 0.950 | **0.905** | **1/12** |
| ms-marco rerank, sigmoid confidence | 0.922 | 0.950 | 0.809 | 0/12 |
| stsb rerank, cosine confidence | 0.843 | 0.895 | 0.841 | 1/12 |
| **labels + rerank + label bonus (shipped)** | **0.961** | **0.973** | **0.889** (at 0.50) | 1/12 |

What it buys, and what it does not:

- **Reranking alone does not fix the cross-page misses.** It repairs one ("Am I
  required to take the TOEFL?") and breaks another, promoting a 0.707-cosine
  answer over a 0.900 one; recall@1 stays 0.922. Program labels plus the bonus
  are what repair them (0.922 → 0.961), and "What are the SPD application
  deadlines?" now returns the SPD page instead of the Biochemistry MS dates.
- **It does cut confident wrong answers** on out-of-scope questions from 5/12 to
  1/12, because the reranker's pick carries a lower cosine than the embedding's
  pick and so falls under the threshold. That is why confidence stays cosine:
  the threshold keeps its meaning and needs no recalibration.
- **Using the cross-encoder score as confidence is worse** (0.809). ms-marco's
  logits are calibrated for search relevance, not for answer-or-abstain: after
  the sigmoid, 12 of 51 real questions fall below 0.5 while no out-of-scope
  question does. Good separation, wrong operating point.
- **The similarity-trained model ranks worse than raw embeddings** (0.843):
  `stsb-distilroberta-base` prefers the vague generic question ("When is the
  application deadline?", 0.491) to the program-specific one (0.409), which is
  the same failure mode the acronym experiment showed.

The candidate window (`RERANK_CANDIDATES = 20`) is a speed/latency trade: every
query now costs 20 cross-encoder predictions instead of one dot product.

Boosting on the *URL path* was probed before labels existed ("SPD" matches
`/commcms/spd/...`): +0.02 and +0.05 changed nothing, +0.10 gained one question
overall and still missed the SPD deadline query, because that answer's cosine
was too far below the generic one. The shipped bonus is the same idea applied to
hand-written program labels instead, where it moves 0.941 → 0.961.

## Known limitations
- Coverage is bounded by `sources.txt`: 45 pages, 741 entries, weighted toward
  admissions, financial aid, student life, health/safety policy and department
  advising. Questions about topics with no FAQ page (NetID passwords, dining
  hours, the academic calendar) are correctly refused, but
  adjacent-but-different questions can still match.
- Labels are hand-written. A page that changes subject keeps its old label
  until someone edits `sources.txt`, and cross-page duplicates only resolve for
  programs that actually have a label.
- Reranking on its own improves abstention, not accuracy (0.841 → 0.905
  decision accuracy with recall unchanged), and it cannot recover a question
  whose right FAQ is ranked below the 20 candidates it is shown. The accuracy
  gain to 0.961 comes from program labels, not from the cross-encoder.
- Answers are returned verbatim from the knowledge base. There is no generation
  step, so an outdated FAQ is an outdated answer. Re-run `ingest.py` to refresh.
- The scraped pages contain smart quotes and occasional "A:" prefixes carried
  over from the source markup; the answer text is otherwise verbatim.
