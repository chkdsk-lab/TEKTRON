#!/usr/bin/env python3
"""Indexador Árbol de Espejos — TEKTRON v5.1
Detecta formato automáticamente:
  T1_*.md → JSON  (narrativa + argumento_central + vocabulario_clave)
  T2_*.md → Markdown (chunking directo por párrafos)
Indexa:
  corpus_hegemonico/     → dominio 'hegemonico'
  corpus_situado_propio/ → dominio 'situado_propio'
"""

import json, glob, os, faiss, sqlite3
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODELO   = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)

TRABAJOS = [
    {
        "carpeta":    "/mnt/tektron/corpus_hegemonico",
        "indice_dir": "/mnt/tektron/indices/hegemonico",
        "nombre":     "hegemonico",
    },
    {
        "carpeta":    "/mnt/tektron/corpus_situado_propio",
        "indice_dir": "/mnt/tektron/indices/situado_propio",
        "nombre":     "situado_propio",
    },
]


def nombre_limpio(path):
    base = os.path.basename(path).replace(".md", "")
    partes = base.split("_", 1)
    if len(partes) > 1 and partes[0] in ("T1", "T2", "A2"):
        base = partes[1]
    return base.replace("_", " ")


def extraer_chunks(archivo):
    """Detecta formato y devuelve (chunks, fuente)."""
    raw    = open(archivo, "r", encoding="utf-8").read().strip()
    fuente = nombre_limpio(archivo)

    if raw.startswith("{"):
        # Formato JSON (T1_)
        data   = json.loads(raw)
        fuente = data.get("fuente", fuente)
        chunks = []
        if data.get("narrativa"):
            chunks.append(data["narrativa"])
        if data.get("argumento_central"):
            chunks.append(data["argumento_central"])
        if data.get("vocabulario_clave"):
            chunks.append(
                f"Vocabulario [{fuente}]: {', '.join(data['vocabulario_clave'])}")
        return chunks, fuente
    else:
        # Formato Markdown/texto (T2_, A2_)
        return SPLITTER.split_text(raw), fuente


def indexar(carpeta, indice_dir, nombre, model):
    os.makedirs(indice_dir, exist_ok=True)
    db_path    = os.path.join(indice_dir, f"{nombre}.db")
    faiss_path = os.path.join(indice_dir, f"{nombre}.faiss")

    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks
                   (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    texto TEXT, fuente TEXT)""")
    conn.commit()

    archivos = glob.glob(os.path.join(carpeta, "*.md"))
    if not archivos:
        print(f"  Sin archivos en {carpeta}")
        return 0

    print(f"\n{'─'*55}")
    print(f"  Dominio  : {nombre}")
    print(f"  Archivos : {len(archivos)}")
    print(f"{'─'*55}")

    todos_chunks  = []
    todos_fuentes = []

    for archivo in sorted(archivos):
        try:
            chunks, fuente = extraer_chunks(archivo)
            todos_chunks.extend(chunks)
            todos_fuentes.extend([fuente] * len(chunks))
            print(f"  OK  {fuente:<44} {len(chunks)} chunks")
        except Exception as e:
            print(f"  ERR {os.path.basename(archivo)}: {e}")

    if not todos_chunks:
        print("  Sin chunks válidos")
        return 0

    print(f"\n  Generando embeddings ({len(todos_chunks)} chunks)...")
    vectores = model.encode(
        todos_chunks, show_progress_bar=True, batch_size=8
    ).astype("float32")

    idx = faiss.IndexFlatL2(768)
    idx.add(vectores)
    faiss.write_index(idx, faiss_path)

    for texto, fuente in zip(todos_chunks, todos_fuentes):
        conn.execute("INSERT INTO chunks (texto, fuente) VALUES (?, ?)",
                     (texto, fuente))
    conn.commit()
    conn.close()

    print(f"\n  ✓ {idx.ntotal} vectores → {faiss_path}")
    print(f"  ✓ {len(todos_chunks)} chunks   → {db_path}")
    return len(todos_chunks)


print("=== Indexador Árbol de Espejos ===")
print("Cargando modelo (~30s en Jetson)...")
model = SentenceTransformer(MODELO)

total = 0
for t in TRABAJOS:
    total += indexar(t["carpeta"], t["indice_dir"], t["nombre"], model)

print(f"\n{'═'*55}")
print(f"  Total: {total} chunks en 2 dominios")
print(f"{'═'*55}")
print("\nReinicia tektron_bridge.py para activar el Árbol.")
