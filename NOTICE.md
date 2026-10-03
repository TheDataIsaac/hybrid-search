# Credits and licenses

## The lessons
The lesson text comes from the **freeCodeCamp curriculum**: <https://github.com/freeCodeCamp/freeCodeCamp>.
The curriculum folder is licensed **CC BY-SA 4.0** (the repository's software is BSD-3-Clause).
Credit: freeCodeCamp.org.

This repository does **not** contain the lessons. The `fetch` command downloads them from a fixed commit
(`835e847c13cf9aec861eaea9525a3491f719c6dd`, set in `config/corpus.toml`).

Some freeCodeCamp blocks come from The Odin Project under a non-commercial license. Any block whose name starts
with `top-` is skipped, and `ingest/convert.py` stops if one gets through.

## The code
Everything else in this repository is MIT licensed (see `LICENSE`).

## The model
Embeddings come from `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0), which runs on your own computer.
