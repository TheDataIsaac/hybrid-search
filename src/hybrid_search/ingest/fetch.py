"""Download the lessons listed in config/corpus.toml from freeCodeCamp's repository.

Uses a sparse checkout at the pinned commit and writes to data/freecodecamp/.
"""

import json
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime

from ..paths import CACHE_DIR, CONFIG_FILE, MANIFEST_FILE


def git(*args, cwd=CACHE_DIR):
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:3])} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def find_blocks(node):
    """Collect every block name in a certification file.

    Newer certifications nest their blocks inside chapters and modules, so we walk the whole file and
    pick up every list stored under the key "blocks".
    """
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "blocks" and isinstance(value, list):
                found += [item for item in value if isinstance(item, str)]
            else:
                found += find_blocks(value)
    elif isinstance(node, list):
        for item in node:
            found += find_blocks(item)
    return found


def load_config():
    with CONFIG_FILE.open("rb") as handle:
        return tomllib.load(handle)


def fetch(force=False):
    config = load_config()
    source, selection = config["source"], config["selection"]
    ref, language = source["ref"], source["language"]

    if force and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    if not (CACHE_DIR / ".git").exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", source["repo"])

    # Fetch the pinned commit, without file contents yet, and look at the structure folder only.
    git("sparse-checkout", "set", "--cone", "curriculum/structure")
    git("fetch", "--depth", "1", "--filter=blob:none", "origin", ref)
    git("checkout", "-q", "--detach", "FETCH_HEAD")
    head = git("rev-parse", "HEAD")
    if head != ref:
        raise SystemExit(f"Expected commit {ref} but got {head}")

    # Read the certification files to find the blocks we need.
    blocks_by_superblock = {}
    skipped = []
    for superblock in selection["superblocks"]:
        path = CACHE_DIR / "curriculum" / "structure" / "superblocks" / f"{superblock}.json"
        if not path.exists():
            raise SystemExit(f"Certification not found at this commit: {superblock}")
        names = find_blocks(json.loads(path.read_text(encoding="utf-8")))
        keep = [b for b in names if not b.startswith(tuple(selection["exclude_block_prefixes"]))]
        skipped += [b for b in names if b not in keep]
        blocks_by_superblock[superblock] = keep

    # Ask git for those block folders (and the structure files), nothing else.
    wanted = sorted({b for blocks in blocks_by_superblock.values() for b in blocks})
    folders = ["curriculum/structure"] + [f"curriculum/challenges/{language}/blocks/{b}" for b in wanted]
    git("sparse-checkout", "set", "--cone", *folders)

    MANIFEST_FILE.write_text(
        json.dumps(
            {
                "source": source["repo"],
                "commit": head,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "blocks_by_superblock": blocks_by_superblock,
                "skipped_blocks": sorted(set(skipped)),
                "license_note": "freeCodeCamp curriculum content is CC BY-SA 4.0. Credit: freeCodeCamp.org.",
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    print(f"Fetched commit {head[:10]}")
    for superblock, blocks in blocks_by_superblock.items():
        print(f"  {superblock}: {len(blocks)} blocks")
    print(f"Skipped {len(set(skipped))} blocks (quizzes, workshops, labs, reviews and Odin Project material)")
    print(f"Saved to {CACHE_DIR}")


if __name__ == "__main__":
    fetch()
