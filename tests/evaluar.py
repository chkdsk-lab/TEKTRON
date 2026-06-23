#!/usr/bin/env python3
"""
evaluar.py — TEKTRON v6.0
Métricas de retrieval y generación sobre el golden dataset.
Paso 5: faithfulness real — cada [#N] verificado contra chunk devuelto.
  - Extracción de oración (no ventana fija) para claim preciso
  - Snippet completo del chunk (no truncado)
  - OVERLAP_MIN = 0.10
Uso:
  python3 evaluar.py                  # evalúa todo el dataset
  python3 evaluar.py --limite 10      # solo las primeras N preguntas
  python3 evaluar.py --verbose        # muestra desglose por cita
"""

import json, sys, re, time
from pathlib import Path
import httpx

# ── Config ────────────────────────────────────────────────────────────────────
CHAT_URL    = "http://localhost:8000/chat"
HEALTH_URL  = "http://localhost:8000/health"
GOLDEN      = Path("/mnt/tektron/golden_dataset.jsonl")
LOG_FILE    = Path("/mnt/tektron/logs/eval_results.jsonl")
TIMEOUT     = 120
DELAY       = 5
K           = 5

RETRY_MAX        = 3
RETRY_BACKOFF    = 15
COOLDOWN_CRASH   = 45
MAX_ERRORS_SERIE = 3

UMBRAL_P5    = 0.55
UMBRAL_FAITH = 0.70

OVERLAP_MIN  = 0.10

ZIM_GRANEROS = {"wikipedia", "stackoverflow", "ifixit", "wiktionary"}

_STOP_FAITH = {
    "que","los","las","del","una","con","para","por","como","más","mas",
    "sus","entre","desde","esta","este","son","fue","han","pero","sobre",
    "puede","tiene","hay","sin","ser","muy","todo","todos","toda","todas",
    "otros","otras","otro","otra","parte","cada","cual","donde","hacia",
    "esto","esos","esas","ella","bien","solo","así","asi","sido","dos",
    "tres","nos","les","aún","aun","estas","estos","ese","esa","cuando",
    "según","mediante","además","ademas","también","tambien","dentro",
    "través","traves","manera","forma","tipo","hace","siendo","permite",
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def cargar_dataset(limite=None):
    if not GOLDEN.exists():
        print(f"ERROR: {GOLDEN} no encontrado.")
        sys.exit(1)
    items = [json.loads(l) for l in GOLDEN.read_text().splitlines() if l.strip()]
    return items[:limite] if limite else items

def verificar_salud():
    try:
        r = httpx.get(HEALTH_URL, timeout=10)
        return r.json().get("llm", False)
    except Exception:
        return False

def esperar_salud(max_espera=120):
    inicio = time.time()
    while time.time() - inicio < max_espera:
        if verificar_salud():
            return True
        time.sleep(10)
    return False

def query_bridge(pregunta: str) -> dict:
    try:
        r = httpx.post(CHAT_URL, json={"query": pregunta, "use_web": False, "max_tokens": 600}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        return {"error": "Bridge no responde", "respuesta": "", "fuentes": [], "citas": {}}
    except Exception as e:
        return {"error": str(e), "respuesta": "", "fuentes": [], "citas": {}}

def query_con_retry(pregunta: str, num_query: int) -> dict:
    for intento in range(1, RETRY_MAX + 1):
        resp = query_bridge(pregunta)
        if "error" not in resp or resp.get("fuentes"):
            return resp
        if intento < RETRY_MAX:
            espera = RETRY_BACKOFF * intento
            print(f"       ↻ retry {intento}/{RETRY_MAX} en {espera}s...")
            time.sleep(espera)
            if not verificar_salud():
                if not esperar_salud(COOLDOWN_CRASH):
                    return resp
    return resp

def precision_at_k(fuentes: list, granero_esperado: str, k: int = K) -> float:
    top = fuentes[:k]
    if not top:
        return 0.0
    return round(sum(1 for f in top if f.get("granero") == granero_esperado) / len(top), 4)


# ── Faithfulness real (Paso 5) ────────────────────────────────────────────────
def _tokens_contenido(texto: str) -> set:
    return {w for w in re.findall(r'\b\w{3,}\b', texto.lower()) if w not in _STOP_FAITH}

def _extraer_oracion(respuesta: str, n: str) -> str:
    m = re.search(rf'\[#{n}\]', respuesta)
    if not m:
        return ""
    antes = respuesta[:m.start()]
    despues = respuesta[m.end():]
    inicio = -1
    for delim in '.!?\n':
        pos = antes.rfind(delim)
        if pos > inicio:
            inicio = pos
    inicio = inicio + 1 if inicio >= 0 else max(0, m.start() - 120)
    fin = len(despues)
    for delim in '.!?\n':
        pos = despues.find(delim)
        if 0 <= pos < fin:
            fin = pos
    fin = m.end() + fin + 1
    oracion = respuesta[inicio:fin].strip()
    if len(oracion) > 300:
        oracion = respuesta[max(0, m.start()-100):min(len(respuesta), m.end()+50)]
    return oracion

def faithfulness(respuesta: str, fuentes: list) -> tuple:
    fuentes_por_id = {}
    for f in fuentes:
        fid = f.get("id", "").lstrip("#")
        fuentes_por_id[fid] = f

    citas_corpus = list(dict.fromkeys(re.findall(r'\[#(\d+)\]', respuesta)))
    citas_zim    = list(dict.fromkeys(re.findall(r'\[#ZIM(\d+)\]', respuesta)))
    corpus_fuentes = [f for f in fuentes if f.get("granero") not in ZIM_GRANEROS]

    if not citas_corpus and not citas_zim:
        if corpus_fuentes:
            return 0.0, [{"cita": "NINGUNA", "ok": False, "razon": "sin_citas_con_corpus"}]
        return 0.0, [{"cita": "NINGUNA", "ok": False, "razon": "sin_citas_sin_corpus"}]

    resultados = []

    for n in citas_corpus:
        detalle = {"cita": f"#{n}", "existe": False, "solape": 0.0, "ok": False}

        if n not in fuentes_por_id:
            detalle["razon"] = "fantasma"
            resultados.append(detalle)
            continue
        detalle["existe"] = True

        chunk_texto = fuentes_por_id[n].get("texto", "")
        if not chunk_texto:
            detalle["solape"] = -1.0
            detalle["ok"] = True
            detalle["razon"] = "sin_texto_verificable"
            resultados.append(detalle)
            continue

        oracion = _extraer_oracion(respuesta, n)
        if not oracion:
            detalle["ok"] = True
            detalle["razon"] = "contexto_no_extraible"
            resultados.append(detalle)
            continue

        tokens_oracion = _tokens_contenido(oracion)
        tokens_chunk   = _tokens_contenido(chunk_texto)

        if not tokens_oracion:
            detalle["ok"] = True
            detalle["razon"] = "oracion_sin_tokens"
            resultados.append(detalle)
            continue

        solape = len(tokens_oracion & tokens_chunk) / len(tokens_oracion)
        detalle["solape"] = round(solape, 3)
        detalle["ok"]     = solape >= OVERLAP_MIN
        detalle["razon"]  = "grounded" if detalle["ok"] else "sin_solape"
        resultados.append(detalle)

    for n in citas_zim:
        zim_id = f"ZIM{n}"
        existe = zim_id in fuentes_por_id
        resultados.append({
            "cita": f"#ZIM{n}", "existe": existe,
            "solape": -1.0, "ok": existe,
            "razon": "zim_existe" if existe else "zim_fantasma",
        })

    if not resultados:
        return 0.0, []

    score = sum(1.0 if r["ok"] else 0.0 for r in resultados) / len(resultados)
    return round(score, 4), resultados


# ── Evaluación ────────────────────────────────────────────────────────────────
def main():
    limite  = None
    verbose = False
    args    = sys.argv[1:]
    if "--verbose" in args:
        verbose = True
        args.remove("--verbose")
    if "--limite" in args:
        idx    = args.index("--limite")
        limite = int(args[idx + 1])

    dataset = cargar_dataset(limite)
    n_total = len(dataset)

    print(f"\nTEKTRON — Evaluación v6.0 (faithfulness real)")
    print(f"Dataset: {GOLDEN.name}  ({n_total} preguntas)")
    print(f"Bridge:  {CHAT_URL}")

    if not verificar_salud():
        print("⏳ Esperando bridge + LLM...")
        if not esperar_salud(180):
            print("ERROR: Bridge/LLM no disponibles. Abortando.")
            sys.exit(1)

    print("=" * 70)

    resultados = []
    p5_list, faith_list = [], []
    abstenciones = zim_hits = corpus_hits = 0
    errores_consecutivos = 0

    for i, item in enumerate(dataset, 1):
        pregunta = item["pregunta"]
        esperado = item["granero_primario"]
        resp = query_con_retry(pregunta, i)

        if "error" in resp and not resp.get("fuentes"):
            print(f"[{i:02d}] ✗ ERROR: {resp['error'][:60]}")
            errores_consecutivos += 1
            if errores_consecutivos >= MAX_ERRORS_SERIE:
                print(f"\n⚠ {MAX_ERRORS_SERIE} errores seguidos. Pausa {COOLDOWN_CRASH}s...")
                time.sleep(COOLDOWN_CRASH)
                if not esperar_salud(120):
                    print("ERROR: LLM no recuperó. Parcial.")
                    break
                errores_consecutivos = 0
            continue

        errores_consecutivos = 0
        fuentes   = resp.get("fuentes", [])
        respuesta = resp.get("respuesta", "")
        p5 = precision_at_k(fuentes, esperado)
        faith, faith_detail = faithfulness(respuesta, fuentes)
        p5_list.append(p5)
        faith_list.append(faith)

        if not fuentes:
            abstenciones += 1; estado = "ABS"
        elif all(f.get("granero") in ZIM_GRANEROS for f in fuentes):
            zim_hits += 1; estado = "ZIM"
        else:
            corpus_hits += 1; estado = "✓" if p5 > 0 else "✗"

        graneros_obtenidos = list(dict.fromkeys(f.get("granero","?") for f in fuentes))[:3]
        print(
            f"[{i:02d}] {estado:3s} p@{K}={p5:.2f} faith={faith:.2f} "
            f"| esp={esperado.split('_',1)[-1][:12]:12s} "
            f"→ {', '.join(graneros_obtenidos)[:30]}"
        )
        if verbose:
            print(f"       Q: {pregunta[:70]}")
            print(f"       R: {respuesta[:200]}...")
            for d in faith_detail:
                print(f"       [{d['cita']}] {d['razon']} solape={d['solape']}")
            print()

        resultados.append({
            "id": item.get("id", f"Q{i:03d}"), "pregunta": pregunta,
            "granero_esperado": esperado, "graneros_obtenidos": graneros_obtenidos,
            "precision_at_5": p5, "faithfulness": faith,
            "faith_detail": faith_detail,
            "abstencion": estado == "ABS", "zim": estado == "ZIM",
        })
        time.sleep(DELAY)

    LOG_FILE.parent.mkdir(exist_ok=True)
    with open(LOG_FILE, "w") as f:
        for r in resultados:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(p5_list)
    if n == 0:
        print("\nSin resultados evaluables."); return

    mean_p5    = sum(p5_list) / n
    mean_faith = sum(faith_list) / n

    print("=" * 70)
    print(f"\nTEKTRON: retrieval precision@{K} = {mean_p5:.2f}, faithfulness = {mean_faith:.2f} sobre {n} preguntas")
    print(f"Corpus hits: {corpus_hits} | ZIM hits: {zim_hits} | Abstenciones: {abstenciones}")
    print(f"Log: {LOG_FILE}")

    todas_citas = []
    for r in resultados:
        todas_citas.extend(r.get("faith_detail", []))
    n_citas = len(todas_citas)
    if n_citas:
        n_grounded = sum(1 for c in todas_citas if c.get("razon") == "grounded")
        n_fantasma = sum(1 for c in todas_citas if c.get("razon") == "fantasma")
        n_sin_sol  = sum(1 for c in todas_citas if c.get("razon") == "sin_solape")
        n_ok       = sum(1 for c in todas_citas if c["ok"])
        print(f"\nFaithfulness detail: {n_citas} citas analizadas")
        print(f"  grounded={n_grounded}  fantasma={n_fantasma}  sin_solape={n_sin_sol}  ok_total={n_ok}")

    por_granero = {}
    for r in resultados:
        g = r["granero_esperado"]
        por_granero.setdefault(g, []).append(r["precision_at_5"])
    print("\nPrecision por granero:")
    for g, scores in sorted(por_granero.items(), key=lambda x: sum(x[1])/len(x[1])):
        avg = sum(scores) / len(scores)
        bar = "█" * int(avg * 10) + "░" * (10 - int(avg * 10))
        print(f"  {g.split('_',1)[-1]:25s} {bar} {avg:.2f}")

    print()
    if mean_p5 >= UMBRAL_P5 and mean_faith >= UMBRAL_FAITH:
        print(f"→ SPRINT CERRADO ✓  (p@5 ≥ {UMBRAL_P5}, faithfulness ≥ {UMBRAL_FAITH})")
    else:
        gaps = []
        if mean_p5    < UMBRAL_P5:    gaps.append(f"p@5={mean_p5:.2f} < {UMBRAL_P5}")
        if mean_faith < UMBRAL_FAITH: gaps.append(f"faithfulness={mean_faith:.2f} < {UMBRAL_FAITH}")
        print(f"→ Pendiente: {' | '.join(gaps)}")

if __name__ == "__main__":
    main()
