#!/usr/bin/env python3
"""
indexar.py — Sprint 1 TEKTRON
Indexación FAISS + BM25 por granero con metadata epistémica.
Corre en el Jetson: python3 indexar.py [--granero 04_extractivismo]
"""
import os, sys, json, pickle, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ── Configuración ─────────────────────────────────────────────────────────────
CORPUS_ROOT = Path("/mnt/tektron/corpus")
MODEL_NAME  = "paraphrase-multilingual-mpnet-base-v2"
CHUNK_WORDS = 500   # palabras por chunk (≈ 500 tok para mpnet)
OVERLAP     = 50    # palabras de solapamiento
BATCH_SIZE  = 32    # reducir a 16 si hay OOM en Jetson

# Tipo epistémico por defecto por granero.
# Para overrides por archivo: crear /mnt/tektron/corpus/tipos_override.json
# Formato: {"nombre_archivo.md": "SITUADO"}
TIPO_DEFAULT = {
    "00_core":                    "HEGEMONICO",  # tratados/leyes internacionales
    "01_epistemologias":          "SITUADO",
    "02_ia_territorio":           "HEGEMONICO",  # papers academia Norte
    "03_legal_territorial":       "HEGEMONICO",  # leyes mexicanas
    "04_extractivismo":           "SITUADO",
    "05_energia":                 "SITUADO",
    "06_geopolitica_tecnologica": "HEGEMONICO",
    "07_ciberseguridad":          "HEGEMONICO",
    "08_tecnologia_supervivencia":"SITUADO",
    "09_soberania_alimentaria":   "SITUADO",
    "10_archivos_historicos":     "SITUADO",
    "11_codigo_arquitecturas":    "HEGEMONICO",
    "12_ciencia_base":            "HEGEMONICO",
    "13_derecho_laboral":         "HEGEMONICO",
    "14_industrial":              "HEGEMONICO",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + CHUNK_WORDS])
        if len(chunk.strip()) > 80:   # descartar chunks basura
            chunks.append(chunk)
        i += CHUNK_WORDS - OVERLAP
    return chunks

def get_tipo(granero_name: str, filename: str, overrides: dict) -> str:
    return overrides.get(filename, TIPO_DEFAULT.get(granero_name, "HEGEMONICO"))

# ── Core ──────────────────────────────────────────────────────────────────────
def indexar_granero(granero_dir: Path, model: SentenceTransformer, overrides: dict) -> int:
    name   = granero_dir.name
    md_dir = granero_dir / "markdown"
    idx_dir = granero_dir / "index"
    idx_dir.mkdir(exist_ok=True)

    archivos = sorted(md_dir.glob("*.md"))
    if not archivos:
        print(f"  [{name}] sin MDs — skip")
        return 0

    # Recopilar todos los chunks del granero
    chunks, metadata = [], []
    for f in archivos:
        texto = f.read_text(errors="ignore").strip()
        tipo  = get_tipo(name, f.name, overrides)
        fecha = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d")
        for chunk in chunk_text(texto):
            chunks.append(chunk)
            metadata.append({
                "granero":         name,
                "tipo_epistemico": tipo,
                "fuente":          f.stem,
                "fecha":           fecha,
                "sha256":          sha256_short(chunk),
            })

    if not chunks:
        print(f"  [{name}] chunks vacíos — skip")
        return 0

    n = len(chunks)
    print(f"  [{name}] {n} chunks de {len(archivos)} archivos...", end=" ", flush=True)

    # 1. Embeddings → FAISS IndexFlatIP (coseno sobre vectores normalizados)
    embeddings = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(idx_dir / "faiss.idx"))

    # 2. BM25
    tokenized = [c.lower().split() for c in chunks]
    with open(idx_dir / "bm25.pkl", "wb") as fh:
        pickle.dump(BM25Okapi(tokenized), fh)

    # 3. Metadata + texto en JSONL (el puente lo usa para reconstruir fuentes)
    with open(idx_dir / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for meta, chunk in zip(metadata, chunks):
            fh.write(json.dumps({**meta, "text": chunk}, ensure_ascii=False) + "\n")

    print(f"OK  ({n} chunks → faiss.idx + bm25.pkl + chunks.jsonl)")
    return n

def main():
    # Argumento opcional: --granero 04_extractivismo
    filtro = None
    if len(sys.argv) == 3 and sys.argv[1] == "--granero":
        filtro = sys.argv[2]

    override_path = CORPUS_ROOT / "tipos_override.json"
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}

    print(f"Cargando {MODEL_NAME} en CPU (no competir con llama-server por VRAM)...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    total_chunks = 0
    for granero_dir in sorted(CORPUS_ROOT.iterdir()):
        if not granero_dir.is_dir():
            continue
        if not (granero_dir / "markdown").exists():
            continue
        if filtro and filtro not in granero_dir.name:
            continue
        total_chunks += indexar_granero(granero_dir, model, overrides)

    print(f"\n✓ Indexación completa — {total_chunks} chunks totales")
    print("  Verificación: python3 indexar.py --test")

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--test":
        # Query de prueba contra un granero prioritario
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME, device="cpu")

        granero = CORPUS_ROOT / "04_extractivismo" / "index"
        index = faiss.read_index(str(granero / "faiss.idx"))
        with open(granero / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        chunks_data = [json.loads(l) for l in (granero / "chunks.jsonl").read_text().splitlines()]

        query = "minería en territorios indígenas Sinaloa"
        q_vec = model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, ids = index.search(q_vec, 3)

        print(f"\nQuery: '{query}'")
        for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
            meta = chunks_data[idx]
            print(f"\n[{rank}] score={score:.4f} | {meta['tipo_epistemico']} | {meta['fuente']}")
            print(f"     {meta['text'][:200]}...")
    else:
        main()
