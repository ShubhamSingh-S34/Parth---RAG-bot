"""
DharmaBot — Full Corpus Builder
Downloads all 700 Bhagavad Gita verses and rebuilds the ChromaDB index.

Run this AFTER the prototype is working to upgrade to the full dataset:
    python setup_corpus.py

Source: github.com/gita/gita (Unlicense — public domain)
"""

import json
import requests
import time
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

# ── Config ─────────────────────────────────────────────────────────────────

CHROMA_PATH    = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "dharmabot_gita"
OUTPUT_FILE    = Path(__file__).parent / "corpus_gita.json"

# Data from ravisiyer/gita-data (GitHub Pages — no auth needed)
BASE_URL = "https://ravisiyer.github.io/gita-data"

# Author ID for English translation (check authors.json to pick your preferred translator)
# Common choices:
#   16 = Swami Sivananda (clear, accessible)
#   17 = Swami Chinmayananda (scholarly)
#   23 = Gambhiropananda (literal)
PREFERRED_AUTHOR_ID = 16

# ── Download & Process ─────────────────────────────────────────────────────

def fetch_json(url: str, label: str):
    print(f"  Downloading {label}...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def build_corpus():
    print("=" * 60)
    print("  DharmaBot — Full Corpus Builder")
    print("=" * 60)

    # Step 1: Download raw data
    print("\n[1/4] Fetching verse data from GitHub...")
    verses       = fetch_json(f"{BASE_URL}/verse.json",       "verses")
    translations = fetch_json(f"{BASE_URL}/translation.json", "translations")
    authors      = fetch_json(f"{BASE_URL}/authors.json",     "authors")

    print(f"      Got {len(verses)} verses, {len(translations)} translations")

    # Step 2: List available English authors
    print("\n[2/4] Available English translators:")
    eng_authors = {a["id"]: a["name"] for a in authors if a.get("language_id") == 1}
    for aid, name in eng_authors.items():
        marker = " ← selected" if aid == PREFERRED_AUTHOR_ID else ""
        print(f"      ID {aid}: {name}{marker}")

    # Step 3: Build translation lookup
    trans_lookup = {}
    for t in translations:
        if t.get("author_id") == PREFERRED_AUTHOR_ID:
            trans_lookup[t["verse_id"]] = t.get("description", "")

    # Fallback: if preferred author doesn't cover all verses, use any English
    fallback = {}
    for t in translations:
        if t.get("author_id") in eng_authors and t["verse_id"] not in fallback:
            fallback[t["verse_id"]] = t.get("description", "")

    # Step 4: Build corpus
    print("\n[3/4] Processing verses...")
    corpus = []
    missing = 0
    for v in verses:
        vid = v["id"]
        english = trans_lookup.get(vid) or fallback.get(vid, "")
        if not english:
            missing += 1
            continue

        corpus.append({
            "id":             f"gita_{v['chapter_number']}_{v['verse_number']}",
            "book":           "bhagavad_gita",
            "chapter":        v["chapter_number"],
            "verse":          v["verse_number"],
            "sanskrit":       v.get("text", ""),
            "transliteration":v.get("transliteration", ""),
            "english":        english,
            "word_meanings":  v.get("word_meanings", ""),
            "speaker":        _guess_speaker(v["chapter_number"]),
        })

    print(f"      Processed: {len(corpus)} verses  |  Missing translations: {missing}")

    # Save JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
    print(f"      Saved to {OUTPUT_FILE}")

    # Step 5: Rebuild ChromaDB
    print("\n[4/4] Rebuilding ChromaDB index...")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Delete old collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
        print("      Deleted old collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    # Add in batches of 100 to avoid memory issues
    BATCH = 100
    for i in range(0, len(corpus), BATCH):
        batch = corpus[i:i + BATCH]
        collection.add(
            ids       = [v["id"] for v in batch],
            documents = [v["english"] for v in batch],
            metadatas = [{
                "chapter": v["chapter"],
                "verse":   v["verse"],
                "speaker": v["speaker"],
                "ref":     f"Gita {v['chapter']}:{v['verse']}",
                "sanskrit":v["sanskrit"][:200] if v["sanskrit"] else "",
            } for v in batch],
        )
        print(f"      Indexed {min(i + BATCH, len(corpus))}/{len(corpus)} verses...", end="\r")
        time.sleep(0.05)  # gentle on memory

    print(f"\n      Done! {collection.count()} verses indexed in ChromaDB.")
    print("\n" + "=" * 60)
    print("  Setup complete! Restart server.py to use the full corpus.")
    print("=" * 60)


def _guess_speaker(chapter: int) -> str:
    """
    Most of the Gita is spoken by Krishna.
    Chapter 1 & early Chapter 2: Arjuna, Dhritarashtra, Sanjaya.
    This is a simplified heuristic — the full corpus includes speaker metadata.
    """
    if chapter == 1:
        return "Arjuna / Sanjaya"
    return "Krishna"


if __name__ == "__main__":
    build_corpus()
