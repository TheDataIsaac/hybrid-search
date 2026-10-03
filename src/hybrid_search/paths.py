"""Where the project's files live."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = ROOT / "config" / "corpus.toml"

# Everything under data/ is downloaded or generated, and is not committed.
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "freecodecamp"  # the download of the lessons
MANIFEST_FILE = DATA_DIR / "fetch_manifest.json"  # what was downloaded, and at which commit
DOCUMENTS_FILE = DATA_DIR / "documents.jsonl"  # one cleaned lesson per line
INDEX_DIR = DATA_DIR / "index"  # chunks and embeddings
