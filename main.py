"""
Assistant IRM GE — Backend FastAPI + ChromaDB + Groq
Support gros fichiers PDF jusqu'a 500MB
"""
import os, uuid, logging
from pathlib import Path
from typing import Optional
from collections import Counter

import fitz
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx, uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("irm-ge")

UPLOAD_DIR = Path("/tmp/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR = Path("/tmp/chroma_db")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 6
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
PORT = int(os.getenv("PORT", 8080))

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = chroma_client.get_or_create_collection(
    name="irm_ge_docs", embedding_function=embed_fn, metadata={"hnsw:space": "cosine"}
)

app = FastAPI(title="Assistant IRM GE", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def extract_pdf_text(path):
    doc = fitz.open(str(path))
    pages = []
    for i, page in enumerate(doc, 1):
        text = page.get_text("text").strip()
        if text: pages.append({"page": i, "text": text})
    doc.close()
    return pages

def chunk_text(text, source, page):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + CHUNK_SIZE]
        if chunk.strip():
            chunks.append({"id": str(uuid.uuid4()), "text": chunk, "metadata": {"source": source, "page": page}})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def index_pdf(path, filename):
    pages = extract_pdf_text(path)
    all_chunks = []
    for p in pages: all_chunks.extend(chunk_text(p["text"], filename, p["page"]))
    if not all_chunks: return 0
    existing = collection.get(where={"source": filename})
    if existing["ids"]: collection.delete(ids=existing["ids"])
    for i in range(0, len(all_chunks), 100):
        batch = all_chunks[i:i+100]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch]
        )
    logger.info(f"Indexed {len(all_chunks)} chunks from {filename}")
    return len(all_chunks)

def retrieve_context(query, tesla=""):
    if collection.count() == 0: return "", []
    results = collection.query(
        query_texts=[f"{tesla} {query}".strip()],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    if not results["documents"] or not results["documents"][0]: return "", []
    parts, sources = [], []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        parts.append(f"[{meta['source']} p.{meta['page']} - {round((1-dist)*100,1)}%]\n{doc}")
        sources.append(meta["source"])
    return "\n\n---\n\n".join(parts), list(set(sources))

def build_system(tesla, context):
    doc_rule = "DOCUMENTATION FOURNIE = SOURCE PRIORITAIRE. Cite: 'Selon votre documentation GE...'" if context else "Pas de documentation. Utilise la litterature IRM."
    ctx_block = f"\n\n=== EXTRAITS PDF GE (PRIORITE ABSOLUE) ===\n{context}\n==================\n" if context else ""
    return f"""Tu es un expert en ingenierie des applications IRM GE Healthcare.
Base tes reponses sur : Haacke MRI Physical Principles, Brown MRI Basic Principles, Nishimura Principles of MRI, ISMRM, guides GE SIGNA officiels.

CHAMP ACTIF : {tesla}

PARAMETRES DE REFERENCE :
T1 - 1.5T: TR 400-700ms, TE 10-20ms | 3T: TR 500-800ms, TE 10-15ms
T2 FSE - 1.5T: TR 3000-6000ms, TE 80-120ms, ETL 12-24, BW 31.25kHz | 3T: ETL<=16, BW>=62.5kHz
FLAIR - 1.5T: TI 2000-2200ms | 3T: TI 2200-2500ms
DWI - 1.5T: BW>=250kHz | 3T: BW>=500kHz, ASSET x3
FIESTA - 1.5T: TR 3.5-5ms | 3T: TR<3.5ms OBLIGATOIRE, phase cycling OBLIGATOIRE
1.5T vs 3T: SNR x1.5-1.8, T1+20-40%, SAR x4, susceptibilite x2-4
GE: ASSET, PURE, IDEAL, HyperSense, LAVA, BRAVO, CUBE, PropellerDWI
ARTEFACTS: ghosting->NEX, susceptibilite->BW, banding->TR, distorsion EPI->BW+ASSET

REGLES :
1. IRM GE UNIQUEMENT. Refuse diagnostic medical, autres marques, autres modalites.
2. Refus: "Hors perimetre - specialise IRM GE uniquement."
3. {doc_rule}
4. Ne fabrique jamais une valeur incertaine.
5. Adapte TOUJOURS au champ {tesla}.
6. Analyse params -> 1)Sequence 2)Problemes 3)Corrections chiffrees 4)Ce qui est correct
{ctx_block}
Reponds en francais. Direct, structure, precis."""

@app.get("/")
def root(): return {"status": "online", "chunks": collection.count()}

@app.get("/health")
def health(): return {"status": "ok", "chunks": collection.count()}

@app.post("/upload")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Seuls les PDF sont acceptes.")
    
    # Lecture par chunks pour supporter les gros fichiers
    path = UPLOAD_DIR / file.filename
    total_size = 0
    max_size = 500 * 1024 * 1024  # 500MB
    
    with open(path, 'wb') as f:
        while chunk := await file.read(1024 * 1024):  # Lit 1MB à la fois
            total_size += len(chunk)
            if total_size > max_size:
                path.unlink(missing_ok=True)
                raise HTTPException(413, "Fichier trop grand (max 500MB).")
            f.write(chunk)
    
    logger.info(f"Received {file.filename} ({total_size / 1024 / 1024:.1f}MB)")
    
    try:
        n = index_pdf(path, file.filename)
    except Exception as e:
        raise HTTPException(500, f"Erreur extraction: {e}")
    
    return {"status": "ok", "filename": file.filename, "chunks": n, "total": collection.count(), "size_mb": round(total_size/1024/1024, 1)}

@app.get("/documents")
def list_documents():
    results = collection.get(include=["metadatas"])
    if not results["metadatas"]: return {"documents": [], "total_chunks": 0}
    counter = Counter(m["source"] for m in results["metadatas"])
    return {"documents": [{"filename": k, "chunks": v} for k, v in sorted(counter.items())], "total_chunks": collection.count()}

@app.delete("/documents/{filename}")
def delete_document(filename: str):
    existing = collection.get(where={"source": filename})
    if not existing["ids"]: raise HTTPException(404, "Non trouve.")
    collection.delete(ids=existing["ids"])
    return {"status": "deleted", "chunks_removed": len(existing["ids"])}

class ChatRequest(BaseModel):
    message: str
    tesla: Optional[str] = "1.5T"
    history: Optional[list] = []

@app.post("/chat")
async def chat(req: ChatRequest):
    if not GROQ_API_KEY: raise HTTPException(500, "GROQ_API_KEY non configuree.")
    context, sources = retrieve_context(req.message, req.tesla)
    system = build_system(req.tesla, context)
    messages = [{"role": "system", "content": system}]
    for m in req.history[-10:]: messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": req.message})
    async with httpx.AsyncClient(timeout=60) as client:
        res = await client.post(GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": messages, "max_tokens": 1500, "temperature": 0.2})
    data = res.json()
    if "error" in data: raise HTTPException(500, data["error"]["message"])
    reply = data["choices"][0]["message"]["content"]
    return {"reply": reply, "sources": sources, "context_used": bool(context), "chunks_in_db": collection.count()}

@app.get("/search")
def search(q: str, n: int = 5):
    if collection.count() == 0: return {"results": []}
    results = collection.query(query_texts=[q], n_results=min(n, collection.count()), include=["documents","metadatas","distances"])
    return {"results": [{"text": doc[:300], "source": meta["source"], "page": meta["page"], "relevance": round((1-dist)*100,1)}
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])]}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=False)
