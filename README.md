# Hybrid search

A small search system over a set of lessons. It combines two ways of searching and merges the results:

- **Keyword search (BM25).** Finds lessons that contain the words of the question, and gives more weight to rare words.
- **Meaning search (embeddings).** Finds lessons that mean the same thing, even when the words differ.
- **Rank fusion.** Merges the two ranked lists, so a lesson that both methods like comes out on top.

The lessons come from [freeCodeCamp's open curriculum](https://github.com/freeCodeCamp/freeCodeCamp) (SQL and
databases, Git, Python, data analysis and charts). They are downloaded when you run the project and are not stored in
this repository.

## How it works

```
fetch  ->  convert  ->  index  ->  search
```

1. **fetch** downloads only the lesson folders we want, at one fixed version of the freeCodeCamp repository.
2. **convert** cleans each lesson file into a document: title, text and a link.
3. **index** cuts each document into chunks of at most 900 characters (chunks do not overlap) and gives every chunk
   an embedding.
4. **search** scores every chunk with keyword search and with meaning search, merges the two rankings, and shows each
   lesson once, at its best chunk.
5. **ask** (optional) gives the best chunks to a language model, which answers using only them and cites the lessons.
   This is RAG: retrieve, then generate. It only passes each lesson's single best chunk, so an answer can miss a
   passage elsewhere in the lesson.

## Run it

Needs Python 3.11 or newer and git.

```
python -m venv .venv
.venv\Scripts\activate                     (on macOS or Linux: source .venv/bin/activate)
pip install -e .

python -m hybrid_search fetch                # download the lessons (about 12 MB)
python -m hybrid_search convert              # clean them into documents
python -m hybrid_search index                # chunk and embed (a few minutes the first time)
python -m hybrid_search search "how do I combine two tables in SQL"
```

To have a language model answer from the best lessons and cite them (needs an OpenAI key in `OPENAI_API_KEY`,
or in a `.env` file in the project folder):

```
python -m hybrid_search ask "what is the difference between a stack and a queue"
```

Try `--mode bm25`, `--mode dense` and `--mode hybrid` on the same question to see how the methods differ.
Each result shows where keyword search and meaning search placed it.

`notebooks/try_it.ipynb` walks through it step by step: real questions, the three search modes side by side, and the language-model answer.

## Tests

The tests run offline in under a second. They need no model download, no index and no API key.

```
pip install -e ".[dev]"
pytest
```

They cover chunking (the size limit, where chunks break, and that no text is lost, repeated or reordered), BM25 (one
score worked out by hand from the formula, rare words, repeated words, chunk length), rank fusion, and search (each
lesson once at its best chunk, the three modes, empty questions). In the tests, meaning search uses a small stand-in
for the model (`tests/helpers.py`) that treats a fixed list of words as having the same meaning.

`tests/test_eval_metrics.py` is a small retrieval eval: 12 made-up lessons and 10 questions. Some questions are worded
differently from their lesson, which keyword search misses, and some name an exact command, which meaning search mixes
up with similar lessons. Run `pytest tests/test_eval_metrics.py -s` to print the table:

| Mode            | MRR@3 | Recall@3 |
| --------------- | ----- | -------- |
| keyword (bm25)  | 0.80  | 0.80     |
| meaning (dense) | 0.73  | 0.80     |
| hybrid          | 0.95  | 1.00     |

The test fails if hybrid stops beating both. These numbers show that the merge can cover each method's blind spot. They
come from made-up lessons and a stand-in model, so they say nothing about quality on the real freeCodeCamp lessons.

**On the real lessons, meaning search wins so far.** Step 4 of `notebooks/try_it.ipynb` asks six real questions
against the real index and model. `python scripts/eval_real_questions.py` runs the same six offline (index built on
23 December 2026):

| Mode            | MRR@10 | Recall@3 | Place of the right lesson, per question |
| --------------- | ------ | -------- | --------------------------------------- |
| keyword (bm25)  | 0.47   | 0.50     | 1, 1, 2, 5, -, 7                        |
| meaning (dense) | 0.79   | 0.83     | 1, 1, 1, 1, 2, 4                        |
| hybrid          | 0.65   | 0.67     | 1, 1, 1, 2, 5, 5                        |

All six are worded in plain English, the case where keyword search is weakest, and none names an exact command. Six
questions are too few to say which mode is best in general; that needs 30 to 50 labelled real questions, including
ones that name a command or keyword. Until then, hybrid stays the default because it is the safer choice when a
question names an exact term, not because it scored best here.

GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on every push and pull request
(`.github/workflows/ci.yml`).

## Layout

```
src/hybrid_search/
  paths.py          where the files live
  generate.py       the `ask` command: search, then a language model answers
  ingest/           fetch.py (download), convert.py (clean into documents)
  retrieval/        chunking.py, bm25.py, embeddings.py, fusion.py, index.py, search.py
config/corpus.toml  which lessons to use, and the fixed version
tests/              offline tests and the small retrieval eval
scripts/            check.sh (the CI checks) and eval_real_questions.py (six real questions)
```

## License and credits

Code: MIT (see `LICENSE`). The lessons are freeCodeCamp's and are licensed CC BY-SA 4.0. Credit: freeCodeCamp.org.
See `NOTICE.md`.
