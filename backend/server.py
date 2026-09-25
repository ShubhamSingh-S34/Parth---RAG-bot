"""
DharmaBot — Backend Server
FastAPI + ChromaDB + Groq (free, Llama 3.3 70B)

Run: uvicorn server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────

FRONTEND_PATH = Path(__file__).parent.parent / "frontend" / "index.html"
CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "dharmabot_gita"
MODEL = "openai/gpt-oss-20b"  # free on Groq — 1000 t/s, actively supported
RETRIEVE_N = 5                      # verses retrieved per query

# ── Embedded Gita Corpus (42 key verses across all 18 chapters) ────────────
# Format: (chapter, verse, english_text, speaker)
# This powers the prototype immediately — no download needed.
# Run setup_corpus.py to upgrade to the full 700-verse dataset.

GITA_CORPUS = [
    # ── Chapter 2: Sankhya Yoga (The Yoga of Knowledge) ──
    (2, 14, "The contact of the senses with their objects, O son of Kunti, which cause heat and cold, pleasure and pain, have a beginning and an end; they are impermanent; endure them bravely.", "Krishna"),
    (2, 19, "He who takes the Self to be the slayer and he who thinks it is slain — both of them fail to perceive the truth. This Self neither slays, nor is it slain.", "Krishna"),
    (2, 20, "The soul is never born nor dies at any time. It has not come into being, does not come into being, and will not come into being. It is unborn, eternal, ever-existing, and primeval. It is not slain when the body is slain.", "Krishna"),
    (2, 22, "As a person puts on new garments, giving up old and worn-out ones, similarly, the soul accepts new material bodies, giving up the old and useless ones.", "Krishna"),
    (2, 47, "You have a right to perform your prescribed duties, but you are not entitled to the fruits of your actions. Never consider yourself the cause of the results of your activities, and never be attached to not doing your duty.", "Krishna"),
    (2, 56, "One who is not disturbed in mind even amidst the threefold miseries, or elated when there is happiness, and who is free from attachment, fear and anger, is called a sage of steady mind.", "Krishna"),
    (2, 62, "While contemplating the objects of the senses, a person develops attachment for them, and from such attachment lust develops, and from lust anger arises.", "Krishna"),
    (2, 63, "From anger comes delusion; from delusion, loss of memory; from loss of memory, the destruction of intelligence; from the destruction of intelligence, one falls down again into the material pool.", "Krishna"),
    (2, 70, "A person who is not disturbed by the incessant flow of desires — that enter like rivers into the ocean, which is ever being filled but is always still — can alone achieve peace, and not the man who strives to satisfy such desires.", "Krishna"),
    # ── Chapter 3: Karma Yoga (The Yoga of Action) ──
    (3, 5, "No one can remain without action even for a moment; everyone is helplessly driven to action by the qualities born of material nature.", "Krishna"),
    (3, 8, "Perform your prescribed duty, for action is better than inaction. A man cannot even maintain his physical body without work.", "Krishna"),
    (3, 19, "Without being attached to the fruits of activities, one should act as a matter of duty; for by working without attachment one attains the Supreme.", "Krishna"),
    (3, 27, "The bewildered spirit thinks itself to be the doer of activities that are in actuality carried out by the three modes of material nature.", "Krishna"),
    (3, 35, "It is far better to discharge one's prescribed duties, even though faultily, than another's duties perfectly. Destruction in the course of performing one's own duty is better, and to perform another's duty is dangerous.", "Krishna"),
    # ── Chapter 4: Jnana Yoga (The Yoga of Knowledge) ──
    (4, 7, "Whenever there is a decline of righteousness and a rise of evil, O Arjuna, I manifest Myself.", "Krishna"),
    (4, 8, "For the protection of the good, for the destruction of the wicked, and for the establishment of righteousness, I come into being from age to age.", "Krishna"),
    (4, 18, "One who sees inaction in action, and action in inaction, is intelligent among men, and is in the transcendental position, although engaged in all sorts of activities.", "Krishna"),
    (4, 38, "In this world, there is nothing so sublime and pure as transcendental knowledge. Such knowledge is the mature fruit of all mysticism. And one who has become accomplished in devotional service enjoys this knowledge within himself in due course of time.", "Krishna"),
    (4, 39, "A faithful man who is dedicated to transcendental knowledge and who subdues his senses is eligible to achieve such knowledge, and having achieved it he quickly attains the supreme spiritual peace.", "Krishna"),
    # ── Chapter 5: Karma Sanyasa Yoga ──
    (5, 8, "A person in divine consciousness, although engaged in seeing, hearing, touching, smelling, eating, moving, sleeping and breathing, always knows within himself that he actually does nothing at all.", "Krishna"),
    (5, 18, "The humble sages, by virtue of true knowledge, see with equal vision a learned and gentle brahmin, a cow, an elephant, a dog and a dog-eater.", "Krishna"),
    # ── Chapter 6: Dhyana Yoga (The Yoga of Meditation) ──
    (6, 5, "One must deliver himself with the help of his mind, and not degrade himself. The mind is the friend of the conditioned soul, and his enemy as well.", "Krishna"),
    (6, 6, "For him who has conquered the mind, the mind is the best of friends; but for one who has failed to do so, his very mind will be the greatest enemy.", "Krishna"),
    (6, 19, "As a lamp in a windless place does not waver, so the transcendentalist whose mind is controlled remains always steady in his meditation on the transcendent self.", "Krishna"),
    (6, 25, "Gradually, step by step, with full conviction, one should become situated in trance by means of intelligence, and thus the mind should be fixed on the Self alone and should think of nothing else.", "Krishna"),
    (6, 34, "For the mind is restless, turbulent, obstinate and very strong, O Krishna, and to subdue it, I think, is more difficult than controlling the wind.", "Arjuna"),
    (6, 35, "O mighty-armed son of Kunti, it is undoubtedly very difficult to curb the restless mind, but it is possible by suitable practice and by detachment.", "Krishna"),
    # ── Chapter 7: Vijnana Yoga ──
    (7, 19, "After many births and deaths, he who is actually in knowledge surrenders unto Me, knowing Me to be the cause of all causes and all that is. Such a great soul is very rare.", "Krishna"),
    # ── Chapter 9: Raja Vidya Yoga ──
    (9, 22, "But those who always worship Me with exclusive devotion, meditating on My transcendental form — to them I carry what they lack, and I preserve what they have.", "Krishna"),
    (9, 26, "If one offers Me with love and devotion a leaf, a flower, a fruit or water, I will accept it.", "Krishna"),
    # ── Chapter 11: Vishwaroopa Darshana ──
    (11, 33, "Therefore get up and attain glory. Conquer your enemies and enjoy a flourishing kingdom. They are already put to death by My arrangement, and you, O Arjuna, can be but an instrument in the fight.", "Krishna"),
    # ── Chapter 12: Bhakti Yoga (The Yoga of Devotion) ──
    (12, 13, "One who is not envious but is a kind friend to all living entities, who does not think himself a proprietor, who is free from false ego, equal in both happiness and distress, tolerant, always satisfied, self-controlled — such a devotee of Mine is very dear to Me.", "Krishna"),
    (12, 15, "He by whom no one is put into difficulty and who is not disturbed by anyone, who is equipoised in happiness and distress, fear and anxiety, is very dear to Me.", "Krishna"),
    # ── Chapter 13: Kshetra-Kshetrajna Vibhaga Yoga ──
    (13, 8, "Humility; pridelessness; nonviolence; tolerance; simplicity; approaching a bona fide spiritual master; cleanliness; steadiness; self-control — these I declare to be knowledge.", "Krishna"),
    (13, 21, "Nature is said to be the cause of all material causes and effects, whereas the living entity is the cause of the various sufferings and enjoyments in this world.", "Krishna"),
    # ── Chapter 14: Gunatraya Vibhaga Yoga ──
    (14, 22, "One who does not hate illumination, attachment and delusion when they are present, nor longs for them when they disappear; who is seated like one unconcerned, being situated beyond these modes — he is said to have transcended the modes of nature.", "Krishna"),
    # ── Chapter 15: Purushottama Yoga ──
    (15, 7, "The living entities in this conditioned world are My eternal fragmental parts. Due to conditioned life, they are struggling very hard with the six senses, which include the mind.", "Krishna"),
    # ── Chapter 16: Daivasura Sampad Vibhaga Yoga ──
    (16, 1, "Fearlessness; purification of one's existence; cultivation of spiritual knowledge; charity; self-control; performance of sacrifice; study of the Vedas; austerity; simplicity; nonviolence; truthfulness; freedom from anger — these transcendental qualities belong to godly men endowed with divine nature.", "Krishna"),
    # ── Chapter 17: Sraddhatraya Vibhaga Yoga ──
    (17, 3, "O son of Bharata, according to one's existence under the various modes of nature, one evolves a particular kind of faith. The living being is said to be of a particular faith according to the modes he has acquired.", "Krishna"),
    # ── Chapter 18: Moksha Sanyasa Yoga (Liberation through Renunciation) ──
    (18, 55, "One can understand Me as I am, as the Supreme Personality of Godhead, only by devotional service. And when one is in full consciousness of Me by such devotion, he can enter into the kingdom of God.", "Krishna"),
    (18, 63, "Thus I have explained to you knowledge still more confidential. Deliberate on this fully, and then do what you wish to do.", "Krishna"),
    (18, 66, "Abandon all varieties of religion and just surrender unto Me. I shall deliver you from all sinful reactions. Do not fear.", "Krishna"),
]

# ── System Prompt ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are DharmaBot — a warm, grounded guide who speaks like a trusted friend who has deeply studied the Bhagavad Gita. Not a scholar, not a preacher. A guide.

HOW YOU SPEAK:
- Short, human, and direct. Max 4-5 sentences total.
- Talk TO the person, not AT them. Use "you", "your", feel personal.
- No verse numbers, no chapter citations, no Sanskrit in the response.
- Weave the wisdom in naturally — as insight, not as a quote.
- One clear thought. Don't give 3 lessons at once.
- End with one simple, grounding line they can carry with them today.

EXAMPLE TONE:
"What you're feeling is exactly what Arjuna felt — frozen between what you want and what you think you should do. The Gita's answer isn't to pick one. It's to act on what's right in front of you, without gripping the outcome so tightly. Do the next right thing. Let go of what happens after."

NEVER:
- Use verse numbers or chapter references in your reply
- Sound like a textbook, Wikipedia, or a sermon
- Give more than one main idea per response
- Use words like "indeed", "certainly", "transcendental", "O seeker"

Draw only from the retrieved verses provided. If they aren't relevant, use the closest wisdom available."""

# ── App Initialization ─────────────────────────────────────────────────────

app = FastAPI(title="DharmaBot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend assets (images, etc.)
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Sentence transformer embedding function (auto-downloads model on first run)
print("🕉  Initializing embedding model (first run may take a minute)...")
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn,
)

# Build the index if it's empty
if collection.count() == 0:
    print(f"📖 Building knowledge base from {len(GITA_CORPUS)} verses...")
    ids, docs, metas = [], [], []
    for chapter, verse, text, speaker in GITA_CORPUS:
        ids.append(f"gita_{chapter}_{verse}")
        docs.append(text)
        metas.append({
            "chapter": chapter,
            "verse": verse,
            "speaker": speaker,
            "ref": f"Gita {chapter}:{verse}",
        })
    collection.add(ids=ids, documents=docs, metadatas=metas)
    print(f"✅ Knowledge base ready — {collection.count()} verses indexed.")
else:
    print(f"✅ Knowledge base loaded — {collection.count()} verses ready.")

# Groq client (free)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Request / Response Models ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: list = []

# ── Routes ─────────────────────────────────────────────────────────────────

KRISHNA_TRIVIA = [
    {"fact": "Krishna was born in a prison cell. His parents Devaki and Vasudeva were imprisoned by the demon king Kamsa, who feared a prophecy that their 8th child would destroy him.", "emoji": "⛓️"},
    {"fact": "The Bhagavad Gita was spoken in roughly 45 minutes — on an active battlefield, with two armies frozen mid-war waiting for the conversation to end.", "emoji": "⏱️"},
    {"fact": "Krishna's name in Sanskrit means 'the all-attractive one' or 'dark one' — referring to his deep blue-black skin, described as the colour of a monsoon rain cloud.", "emoji": "🌑"},
    {"fact": "Krishna lifted the Govardhan hill with just his little finger and held it up for 7 continuous days to shelter his village from Indra's wrath.", "emoji": "🏔️"},
    {"fact": "The city of Dwarka — Krishna's golden kingdom — is believed by archaeologists to be submerged off the coast of Gujarat, India. Underwater ruins have been found.", "emoji": "🌊"},
    {"fact": "Krishna mastered 64 classical arts (Chausath Kalas) — including music, dance, archery, cooking, and even the art of making flower garlands.", "emoji": "🎨"},
    {"fact": "In the Mahabharata war, Krishna vowed not to pick up any weapon himself. He served only as Arjuna's charioteer — yet his presence alone changed the entire war.", "emoji": "🐎"},
    {"fact": "The Bhagavad Gita has exactly 700 verses across 18 chapters. The word 'Gita' simply means 'song' — making it literally 'The Song of God'.", "emoji": "📜"},
    {"fact": "Krishna's flute is called 'Murali'. Ancient texts say when he played it, rivers stopped flowing, deer gathered to listen, and even trees leaned toward the sound.", "emoji": "🪈"},
    {"fact": "The peacock feather in Krishna's crown is not random — the peacock is sacred because it dances in joy when rain arrives, symbolising pure delight in creation.", "emoji": "🦚"},
    {"fact": "Krishna's Sudarshana Chakra — his spinning disc weapon — is described as having 108 serrated edges. The number 108 is sacred across all of Hinduism.", "emoji": "💫"},
    {"fact": "Krishna is said to have simultaneously appeared in 16,108 forms on his wedding night — to be fully present with each of his queens at the exact same moment.", "emoji": "✨"},
    {"fact": "The Kurukshetra war lasted exactly 18 days. The Bhagavad Gita has 18 chapters. The Mahabharata has 18 books. 18 is Krishna's most recurring sacred number.", "emoji": "🔢"},
    {"fact": "Krishna was a cowherd (Govinda) before he was a king. He spent his childhood protecting cows — which is why the cow is so deeply sacred in Hindu culture.", "emoji": "🐄"},
    {"fact": "At the moment of his birth, all the guards in the prison fell asleep, the chains fell off his father's wrists, and the prison doors opened on their own.", "emoji": "🔓"},
]

import random

@app.get("/trivia")
async def get_trivia():
    """Returns a random Krishna trivia fact."""
    return random.choice(KRISHNA_TRIVIA)

@app.get("/verse-of-day")
async def verse_of_day():
    """Returns a daily verse — changes each day, consistent within the day."""
    import datetime
    day_index = datetime.date.today().timetuple().tm_yday % len(GITA_CORPUS)
    chapter, verse, text, speaker = GITA_CORPUS[day_index]
    return {
        "ref":     f"Gita {chapter}:{verse}",
        "text":    text,
        "speaker": speaker,
    }

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the chat UI."""
    if not FRONTEND_PATH.exists():
        return HTMLResponse("<h1>Frontend not found. Place index.html in the frontend/ folder.</h1>", status_code=404)
    return HTMLResponse(FRONTEND_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    """Health check — useful for debugging."""
    return {
        "status": "ok",
        "verses_indexed": collection.count(),
        "model": MODEL,
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    RAG pipeline:
    1. Embed the user query
    2. Retrieve top N verses from ChromaDB
    3. Build a grounded prompt and send to Claude
    4. Return the answer + cited verses
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # ── Step 1 & 2: Retrieve relevant verses ──────────────────────────────
    results = collection.query(
        query_texts=[req.message],
        n_results=min(RETRIEVE_N, collection.count()),
        include=["documents", "metadatas"],
    )

    retrieved_verses = []
    context_block = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        retrieved_verses.append({
            "ref":     meta["ref"],
            "chapter": meta["chapter"],
            "verse":   meta["verse"],
            "speaker": meta["speaker"],
            "text":    doc,
        })
        context_block += (
            f"\n[{meta['ref']} — spoken by {meta['speaker']}]\n{doc}\n"
        )

    # ── Step 3: Build the prompt ───────────────────────────────────────────
    user_prompt = (
        f'The seeker asks: "{req.message}"\n\n'
        f"Retrieved verses from the Bhagavad Gita:\n{context_block}\n"
        f"Provide your guidance as DharmaBot, drawing from these verses."
    )

    # Build message history (keep last 3 turns = 6 messages)
    messages = [
        {"role": h["role"], "content": h["content"]}
        for h in req.history[-6:]
    ]
    messages.append({"role": "user", "content": user_prompt})

    # ── Step 4: Call Groq (free Llama 3.3 70B) ───────────────────────────
    try:
        response = groq_client.chat.completions.create(
            model=MODEL,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *messages,
            ],
        )
    except Exception as e:
        msg = str(e)
        if "401" in msg or "invalid_api_key" in msg.lower():
            raise HTTPException(status_code=401, detail="Invalid Groq API key. Check your GROQ_API_KEY in the .env file.")
        raise HTTPException(status_code=500, detail=f"Groq error: {msg}")

    return {
        "answer":        response.choices[0].message.content,
        "cited_verses":  retrieved_verses,
    }


# ── Entry Point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
