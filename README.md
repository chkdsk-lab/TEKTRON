# TEKTRON: Arquitectura RAG-Edge Soberana

**Sistema de IA de borde, offline-first, para análisis crítico situado desde el Sur Global.**

## Descripción
TEKTRON es una infraestructura de Retrieval-Augmented Generation (RAG) diseñada para ejecutarse 100% offline en una NVIDIA Jetson Orin Nano 8GB. Combina:
- Modelo de lenguaje cuantizado: Qwen3-4B-Q4_K_M (servido con llama.cpp).
- Pipeline de recuperación híbrida: FAISS + BM25 + CrossEncoder.
- Motor dialéctico: Árbol de Espejos (confronta narrativa hegemónica vs. conocimiento situado).
- Auditabilidad forense: Logs encadenados con SHA-256.

## Arquitectura
- Hardware: Jetson Orin Nano 8GB + NVMe SSD + MikroTik hEX S.
- Modelo: Qwen3-4B-Q4_K_M (puerto 8080).
- API: FastAPI (puerto 8000, tektron_bridge.py).
- Embeddings: paraphrase-multilingual-mpnet-base-v2.
- Reranking: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1.
- Corpus: 15 graneros temáticos + corpus HEGEMÓNICO y SITUADO.

## Cómo ejecutar
1. Clona el repositorio:
   git clone https://github.com/tu-usuario/tektron.git
   cd tektron
2. Instala dependencias:
   pip install -r requirements.txt
3. Configura el entorno (ver documentos en docs/).

## Estructura
tektron/
├── docs/              # Documentación técnica
├── src/
│   ├── bridge/        # API y lógica principal
│   ├── rag/           # Pipeline de recuperación
│   └── scripts/       # Scripts de configuración
├── config/           # Configuraciones
├── tests/            # Pruebas
└── corpus/           # Ejemplo de estructura de corpus
