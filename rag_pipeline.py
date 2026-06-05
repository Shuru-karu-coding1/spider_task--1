"""
rag_pipeline.py
===============
SPML Task 1 - Applied ML Domain
RAG Pipeline over NLP / LLM Research Papers

Papers covered:
  1. Attention Is All You Need          (Transformers)
  2. BERT                               (Bidirectional pre-training)
  3. GPT-3                              (Few-shot learners)
  4. RAG                                (Retrieval-Augmented Generation)
  5. Sentence-BERT                      (Sentence embeddings)
  6. LoRA                               (Low-rank adaptation)
  7. Llama 2                            (Open foundation model)

Pipeline steps:
  1. Download PDFs from arXiv
  2. Extract and clean text (PyMuPDF)
  3. Chunk text with overlap
  4. Embed chunks (sentence-transformers)
  5. Store in FAISS vector index
  6. Retrieve top-k chunks for a query
  7. Generate answer via Groq API (llama-3.3-70b-versatile)
"""

import os
import re
import json
import time
import pickle
import requests
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# PDF text extraction
import fitz  # PyMuPDF

# Embeddings
from sentence_transformers import SentenceTransformer

# Vector store
import faiss

# PAPER REGISTRY

PAPERS = [
    {
        "id"      : "transformers",
        "title"   : "Attention Is All You Need",
        "short"   : "Transformers",
        "url"     : "https://arxiv.org/pdf/1706.03762.pdf",
        "topics"  : ["attention", "self-attention", "transformer", "encoder", "decoder",
                     "multi-head", "positional encoding", "sequence to sequence"],
    },
    {
        "id"      : "bert",
        "title"   : "BERT: Pre-training of Deep Bidirectional Transformers",
        "short"   : "BERT",
        "url"     : "https://arxiv.org/pdf/1810.04805.pdf",
        "topics"  : ["bert", "bidirectional", "pre-training", "masked language model",
                     "next sentence prediction", "fine-tuning", "classification"],
    },
    {
        "id"      : "gpt3",
        "title"   : "Language Models are Few-Shot Learners (GPT-3)",
        "short"   : "GPT-3",
        "url"     : "https://arxiv.org/pdf/2005.14165.pdf",
        "topics"  : ["gpt", "few-shot", "in-context learning", "autoregressive",
                     "language model", "prompt", "zero-shot", "one-shot"],
    },
    {
        "id"      : "rag",
        "title"   : "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "short"   : "RAG",
        "url"     : "https://arxiv.org/pdf/2005.11401.pdf",
        "topics"  : ["retrieval", "augmented generation", "rag", "dense passage retrieval",
                     "knowledge intensive", "open domain qa", "hallucination"],
    },
    {
        "id"      : "sbert",
        "title"   : "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
        "short"   : "Sentence-BERT",
        "url"     : "https://arxiv.org/pdf/1908.10084.pdf",
        "topics"  : ["sentence embedding", "siamese", "semantic similarity",
                     "sentence-bert", "sbert", "cosine similarity", "semantic search"],
    },
    {
        "id"      : "lora",
        "title"   : "LoRA: Low-Rank Adaptation of Large Language Models",
        "short"   : "LoRA",
        "url"     : "https://arxiv.org/pdf/2106.09685.pdf",
        "topics"  : ["lora", "low-rank", "adaptation", "fine-tuning", "parameter efficient",
                     "rank decomposition", "adapter", "training cost"],
    },
    {
        "id"      : "llama2",
        "title"   : "Llama 2: Open Foundation and Fine-Tuned Chat Models",
        "short"   : "Llama 2",
        "url"     : "https://arxiv.org/pdf/2307.09288.pdf",
        "topics"  : ["llama", "llama2", "open source", "rlhf", "reinforcement learning",
                     "chat", "instruction tuning", "safety", "helpfulness"],
    },
]

# CONFIG

DATA_DIR        = Path("./papers")           # where PDFs are stored
INDEX_PATH      = Path("./faiss_index.bin")  # serialised FAISS index
CHUNKS_PATH     = Path("./chunks.pkl")       # serialised chunk metadata
EMBED_MODEL     = "all-MiniLM-L6-v2"        # fast, accurate sentence-transformer
CHUNK_SIZE      = 500                        # characters per chunk
CHUNK_OVERLAP   = 100                        # overlap between consecutive chunks
TOP_K           = 5                          # chunks retrieved per query
MIN_CHUNK_LEN   = 80                         # discard very short chunks (headers etc.)


def load_embedding_model(embed_model: str = EMBED_MODEL) -> SentenceTransformer:
    """
    Load the embedding model from the local Hugging Face cache first.

    SentenceTransformer may try to check Hugging Face metadata even when the
    model is already cached. On restricted networks that can fail before the
    local files are used, so we prefer an offline load and fall back to an
    online download only if the model is not cached yet.
    """
    try:
        return SentenceTransformer(embed_model, local_files_only=True)
    except Exception:
        try:
            return SentenceTransformer(embed_model)
        except Exception as online_error:
            raise RuntimeError(
                "Could not load embedding model "
                f"'{embed_model}'. If this is the first run, connect to the "
                "internet once so SentenceTransformer can download it. "
                "After it is cached, the pipeline can load it locally."
            ) from online_error


# STEP 1 - DOWNLOAD PDFs

def download_papers(papers: List[Dict], data_dir: Path) -> None:
    """Download all papers from arXiv if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)

    for paper in papers:
        dest = data_dir / f"{paper['id']}.pdf"
        if dest.exists():
            print(f"  [SKIP] {paper['short']} - already downloaded")
            continue

        print(f"  [DL]   {paper['short']} ...")
        headers = {"User-Agent": "Mozilla/5.0 (research-rag-pipeline)"}

        for attempt in range(3):
            try:
                resp = requests.get(paper["url"], headers=headers, timeout=60)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
                print(f"         Saved -> {dest}  ({len(resp.content) // 1024} KB)")
                time.sleep(1)   # polite delay between downloads
                break
            except Exception as e:
                print(f"         Attempt {attempt+1} failed: {e}")
                time.sleep(3)
        else:
            print(f"  [FAIL] Could not download {paper['short']}")


# STEP 2 - EXTRACT TEXT FROM PDFs

def extract_text(pdf_path: Path) -> str:
    """Extract and lightly clean text from a PDF using PyMuPDF."""
    doc  = fitz.open(str(pdf_path))
    text = ""

    for page in doc:
        page_text = page.get_text("text")
        text += page_text + "\n"

    doc.close()

    # Basic cleaning
    # Remove hyphenated line-breaks (common in academic PDFs)
    text = re.sub(r"-\n", "", text)
    # Collapse excessive whitespace / blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# STEP 3 - CHUNK TEXT

def chunk_text(
    text      : str,
    paper_meta: Dict,
    chunk_size: int = CHUNK_SIZE,
    overlap   : int = CHUNK_OVERLAP,
) -> List[Dict]:
    """
    Split paper text into overlapping character-level chunks.
    Each chunk carries metadata: paper id, title, short name, chunk index.
    """
    chunks = []
    start  = 0
    idx    = 0

    while start < len(text):
        end   = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if len(chunk) >= MIN_CHUNK_LEN:
            chunks.append({
                "paper_id"   : paper_meta["id"],
                "paper_title": paper_meta["title"],
                "paper_short": paper_meta["short"],
                "chunk_idx"  : idx,
                "text"       : chunk,
            })
            idx += 1

        start += chunk_size - overlap  # slide window forward

    return chunks


# STEP 4 - BUILD VECTOR INDEX

def build_index(
    papers   : List[Dict],
    data_dir : Path,
    index_path: Path,
    chunks_path: Path,
    embed_model: str = EMBED_MODEL,
) -> Tuple[faiss.Index, List[Dict], SentenceTransformer]:
    """
    Load / build a FAISS flat-L2 index over all paper chunks.
    Saves index and chunk metadata to disk for reuse.
    """

    # Load embedding model
    print(f"\n[EMBED] Loading model: {embed_model}")
    model = load_embedding_model(embed_model)

    # If cached, reload from disk
    if index_path.exists() and chunks_path.exists():
        print("[INDEX] Loading cached FAISS index and chunks...")
        index = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            all_chunks = pickle.load(f)
        print(f"[INDEX] Loaded {len(all_chunks)} chunks, index size={index.ntotal}")
        return index, all_chunks, model

    # Build from scratch
    all_chunks: List[Dict] = []

    print("\n[BUILD] Extracting and chunking papers...")
    for paper in papers:
        pdf_path = data_dir / f"{paper['id']}.pdf"
        if not pdf_path.exists():
            print(f"  [SKIP] {paper['short']} - PDF not found")
            continue

        text   = extract_text(pdf_path)
        chunks = chunk_text(text, paper)
        all_chunks.extend(chunks)
        print(f"  {paper['short']:15s} -> {len(text):>7,} chars -> {len(chunks):>4} chunks")

    print(f"\n[BUILD] Total chunks: {len(all_chunks)}")

    # Embed all chunks
    print("[EMBED] Encoding chunks (this may take a minute)...")
    texts      = [c["text"] for c in all_chunks]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # cosine similarity via dot product
    )

    # Build FAISS index (Inner Product = cosine for normalised vecs)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # exact search, inner product
    index.add(embeddings.astype(np.float32))

    # Persist to disk
    faiss.write_index(index, str(index_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(all_chunks, f)

    print(f"[INDEX] Built and saved. Total vectors: {index.ntotal}")
    return index, all_chunks, model


# STEP 5 - RETRIEVE RELEVANT CHUNKS

def retrieve(
    query      : str,
    index      : faiss.Index,
    all_chunks : List[Dict],
    embed_model: SentenceTransformer,
    top_k      : int = TOP_K,
) -> List[Dict]:
    """
    Embed the query, search FAISS, return top-k chunks with scores.
    Deduplicates by paper so at most 2 chunks per paper appear
    (unless top_k is very large), encouraging multi-paper coverage.
    """
    q_vec = embed_model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    scores, indices = index.search(q_vec, top_k * 3)  # fetch more, then filter

    results = []
    paper_count: Dict[str, int] = {}

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = all_chunks[idx].copy()
        chunk["score"] = float(score)

        # Allow up to 2 chunks per paper to keep diversity.
        pid = chunk["paper_id"]
        if paper_count.get(pid, 0) < 2:
            results.append(chunk)
            paper_count[pid] = paper_count.get(pid, 0) + 1

        if len(results) >= top_k:
            break

    return results


# STEP 6 - BUILD PROMPT

def build_prompt(query: str, chunks: List[Dict]) -> str:
    """
    Construct the RAG prompt that is sent to the LLM.
    Includes retrieved context with source labels.
    """
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        block = (
            f"[Source {i}: {chunk['paper_short']} - \"{chunk['paper_title']}\"]\n"
            f"{chunk['text']}"
        )
        context_blocks.append(block)

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a helpful AI research assistant specializing in NLP and Large Language Models.
You have been given relevant excerpts from research papers to answer the user's question.

INSTRUCTIONS:
- Answer based ONLY on the provided context.
- Always mention which paper(s) your answer comes from (e.g., "According to the Transformers paper...").
- If the context doesn't contain enough information, say: "The provided papers don't contain sufficient information to answer this confidently."
- For comparison questions, explicitly compare across papers.
- Be clear, concise, and accurate.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:"""

    return prompt


# STEP 7 - GENERATE ANSWER

def generate_answer(
    prompt    : str,
    api_key   : Optional[str] = None,
    model     : str = "llama-3.3-70b-versatile",
    max_tokens: int = 1024,
) -> str:
    """
    Call the Groq API with the RAG prompt.
    Uses llama-3.3-70b-versatile - fast, free, and strong.
    Falls back gracefully if no API key is provided.
    """
    key = api_key or os.environ.get("GROQ_API_KEY", "")

    if not key:
        return (
            "WARNING: No GROQ_API_KEY found. "
            "Set it via: os.environ['GROQ_API_KEY'] = 'your-key-here'\n\n"
            "Get a free key at: https://console.groq.com\n"
            "Retrieved context was found - add your API key to generate an answer."
        )

    from groq import Groq
    client   = Groq(api_key=key)
    response = client.chat.completions.create(
        model      = model,
        max_tokens = max_tokens,
        messages   = [{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# PUBLIC API - single function to call from UI / notebook

class RAGPipeline:
    """
    High-level wrapper around the full RAG pipeline.
    Initialise once, then call .query() for every question.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key    = api_key or os.environ.get("GROQ_API_KEY", "")
        self.index      = None
        self.all_chunks = None
        self.embed_model= None
        self._ready     = False

    def setup(self, skip_download: bool = False) -> None:
        """Download papers, build (or load) FAISS index, load embedding model."""
        if not skip_download:
            print("\n-- Step 1: Downloading papers ---------------------------")
            download_papers(PAPERS, DATA_DIR)

        print("\n-- Step 2: Building / loading FAISS index ---------------")
        self.index, self.all_chunks, self.embed_model = build_index(
            PAPERS, DATA_DIR, INDEX_PATH, CHUNKS_PATH
        )
        self._ready = True
        print("\nRAG Pipeline ready!\n")

    def query(
        self,
        question   : str,
        top_k      : int = TOP_K,
        return_sources: bool = True,
    ) -> Dict:
        """
        End-to-end query: retrieve -> prompt -> generate -> return.

        Returns a dict with:
          - answer       : str
          - sources      : List[Dict]  (retrieved chunks + scores)
          - prompt       : str
        """
        if not self._ready:
            raise RuntimeError("Call .setup() before .query()")

        # 1. Retrieve
        chunks = retrieve(question, self.index, self.all_chunks, self.embed_model, top_k)

        # 2. Build prompt
        prompt = build_prompt(question, chunks)

        # 3. Generate
        answer = generate_answer(prompt, self.api_key)

        # 4. Deduplicate sources for display
        seen   = set()
        unique_sources = []
        for c in chunks:
            if c["paper_id"] not in seen:
                unique_sources.append({
                    "paper_id"   : c["paper_id"],
                    "paper_short": c["paper_short"],
                    "paper_title": c["paper_title"],
                    "score"      : round(c["score"], 4),
                })
                seen.add(c["paper_id"])

        return {
            "answer" : answer,
            "sources": unique_sources if return_sources else [],
            "chunks" : chunks,
            "prompt" : prompt,
        }

    def get_paper_list(self) -> List[Dict]:
        """Return the list of ingested papers."""
        return [{"id": p["id"], "title": p["title"], "short": p["short"]} for p in PAPERS]


# QUICK CLI TEST

if __name__ == "__main__":
    rag = RAGPipeline()
    rag.setup()

    test_questions = [
        "How does self-attention differ from recurrence?",
        "What problem does RAG solve?",
        "How does LoRA reduce training cost?",
        "Difference between BERT and GPT",
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print('='*60)
        result = rag.query(q)
        print(f"\nA: {result['answer']}")
        print(f"\nSources used:")
        for s in result["sources"]:
            print(f"  - {s['paper_short']} (score={s['score']})")
