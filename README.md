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
3. **index** cuts each document into chunks of at most 900 characters and gives every chunk an embedding.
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

## Layout

```
src/hybrid_search/
  paths.py          where the files live
  generate.py       the `ask` command: search, then a language model answers
  ingest/           fetch.py (download), convert.py (clean into documents)
  retrieval/        chunking.py, bm25.py, embeddings.py, fusion.py, index.py, search.py
config/corpus.toml  which lessons to use, and the fixed version
```

## License and credits

Code: MIT (see `LICENSE`). The lessons are freeCodeCamp's and are licensed CC BY-SA 4.0. Credit: freeCodeCamp.org.
See `NOTICE.md`.
