"""API FastAPI integrada para o sistema 5playsports SCIENCE.

Passo 4 de 4:
Orquestra `vision_tracker.py`, `kinematics_engine.py` e `video_renderer.py`,
disponibilizando CORS liberado, arquivos estáticos em `/outputs` e os endpoints:
- POST /api/analisar-video
- PATCH /api/sessao/{sessao_id}/atletas
- GET /api/sessao/{sessao_id}/exportar-csv
- GET /health
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import gc
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Reduz consumo de memória e desativa telemetria/buffers extras em contêineres pequenos (ex.: Render 512 MB)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("ULTRALYTICS_SETTINGS", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import cv2
try:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .kinematics_engine import (
    COLUNAS_CSV,
    gerar_csv,
    processar_telemetria_atletas,
)
from .video_renderer import renderizar_video_anotado
from .vision_tracker import (
    PRESETS_MEDIDAS_CAMPO,
    calcular_homografia,
    rastrear_atletas,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("5playsports.api")


def _obter_metricas_ram() -> Dict[str, float]:
    """Lê VmRSS atual e VmHWM (pico) via /proc/self/status (Linux) ou resource.getrusage."""
    rss_mb = -1.0
    peak_rss_mb = -1.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for linha in status_file:
                if linha.startswith("VmRSS:"):
                    rss_mb = float(linha.split()[1]) / 1024.0
                elif linha.startswith("VmHWM:"):
                    peak_rss_mb = float(linha.split()[1]) / 1024.0
    except OSError:
        pass
    if peak_rss_mb < 0:
        try:
            import resource

            peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            peak_rss_mb = rss_mb
    if rss_mb < 0:
        rss_mb = peak_rss_mb
    return {
        "rss_mb": round(rss_mb, 1) if rss_mb >= 0 else -1.0,
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb >= 0 else -1.0,
    }


def _obter_ram_mb() -> float:
    """Mantém leitura direta de VmRSS atual em MB para logs enxutos."""
    return _obter_metricas_ram()["rss_mb"]


def _log_uso_ram(sessao_id: str, etapa: str) -> None:
    ram_mb = _obter_ram_mb()
    if ram_mb >= 0:
        logger.info("[RAM] sessao=%s etapa=%s VmRSS=%.1f MB", sessao_id, etapa, ram_mb)


def _emitir_log_job(
    job_id: str,
    status: str,
    duration_ms: Optional[Dict[str, float]] = None,
    error_code: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Emite linha JSON estruturada por job com tempos por etapa e pico de RSS."""
    ram = _obter_metricas_ram()
    payload: Dict[str, Any] = {
        "job_id": job_id,
        "status": status,
        "duration_ms": duration_ms or {},
        "rss_mb": ram["rss_mb"],
        "peak_rss_mb": ram["peak_rss_mb"],
        "error_code": error_code,
    }
    if extra:
        payload.update(extra)
    nivel = logging.ERROR if status == "error" else logging.INFO
    logger.log(nivel, "%s", json.dumps(payload, ensure_ascii=False))


def _ler_env_float(nome: str, padrao: float, minimo: float = 0.01) -> float:
    bruto = (os.environ.get(nome) or "").strip()
    if not bruto:
        return padrao
    try:
        return max(minimo, float(bruto))
    except ValueError:
        logger.warning("Variável %s inválida (%r); usando padrão %.2f.", nome, bruto, padrao)
        return padrao


# Diretórios base do back-end
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

EXTENSOES_VIDEO_PERMITIDAS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_DURACAO_UPLOAD_SEG = _ler_env_float("MAX_CLIP_DURATION_SEC", 30.0, minimo=1.0)
MAX_UPLOAD_MB = _ler_env_float("MAX_UPLOAD_MB", 60.0, minimo=1.0)
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
OUTPUT_TTL_HOURS = _ler_env_float("OUTPUT_TTL_HOURS", 2.0, minimo=0.05)
MAX_IDADE_ARQUIVOS_SEG = int(OUTPUT_TTL_HOURS * 3600)
RETRY_AFTER_SEG = max(1, int(_ler_env_float("RETRY_AFTER_SEC", 15.0, minimo=1.0)))
REGEX_SESSAO_ID = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")

# Armazenamento em memória apoiado por persistência local em JSON
SESSOES_MEMORIA: Dict[str, Dict[str, Any]] = {}
_ULTIMA_LIMPEZA_TS: float = 0.0
# Trava global para impedir 2 processamentos simultâneos (protege worker WEB_CONCURRENCY=1 contra OOM)
PROCESSAMENTO_LOCK = threading.Lock()
UPLOAD_CHUNK_BYTES = 256 * 1024  # 256 KB


def limpar_arquivos_temporarios_antigos(
    max_idade_seg: Optional[int] = None,
) -> Dict[str, Union[int, float]]:
    """Remove arquivos mais antigos que OUTPUT_TTL_HOURS em data/uploads e data/outputs."""
    limite_seg = MAX_IDADE_ARQUIVOS_SEG if max_idade_seg is None else int(max_idade_seg)
    agora = time.time()
    removidos = 0
    bytes_liberados = 0

    for diretorio in (UPLOADS_DIR, OUTPUTS_DIR):
        if not diretorio.exists():
            continue
        for item in diretorio.iterdir():
            if not item.is_file() or item.name == ".gitkeep":
                continue
            try:
                stat = item.stat()
                idade = agora - stat.st_mtime
                if idade > limite_seg:
                    tamanho = int(stat.st_size)
                    item.unlink(missing_ok=True)
                    removidos += 1
                    bytes_liberados += tamanho
                    if item.name.endswith("_sessao.json"):
                        sid = item.name.removesuffix("_sessao.json")
                        SESSOES_MEMORIA.pop(sid, None)
            except OSError:
                logger.warning("Não foi possível remover arquivo temporário: %s", item)

    mb_liberados = round(bytes_liberados / (1024.0 * 1024.0), 2)
    if removidos > 0:
        logger.info(
            "[LIMPEZA_TTL] ttl_horas=%.2f arquivos_removidos=%d mb_liberados=%.2f",
            limite_seg / 3600.0,
            removidos,
            mb_liberados,
        )
    return {"arquivos_removidos": removidos, "mb_liberados": mb_liberados}


def _executar_limpeza_periodica(forcar: bool = False) -> None:
    """Executa limpeza oportunista antes de novos jobs (ou no máximo a cada 5 min se não forçada)."""
    global _ULTIMA_LIMPEZA_TS
    agora = time.time()
    if forcar or (agora - _ULTIMA_LIMPEZA_TS >= 300):
        _ULTIMA_LIMPEZA_TS = agora
        limpar_arquivos_temporarios_antigos()


@asynccontextmanager
async def _lifespan(_: FastAPI):
    limpar_arquivos_temporarios_antigos()
    yield


class AtletaAtualizacao(BaseModel):
    """Payload de atualização de etiqueta ou visibilidade de um atleta na sessão."""

    id: Optional[int] = Field(default=None, description="ID do tracker (alias principal)")
    tracker_id: Optional[int] = Field(default=None, description="Alias alternativo de ID")
    tag_atual: Optional[str] = Field(default=None, max_length=80)
    Atleta: Optional[str] = Field(default=None, max_length=80)
    visivel: Optional[bool] = Field(default=None)


class AtletasPatchWrapper(BaseModel):
    """Permite receber tanto uma lista direta quanto um objeto {atletas: [...]}."""

    atletas: List[AtletaAtualizacao]


app = FastAPI(
    title="5playsports SCIENCE API",
    description="API de Visão Computacional e Telemetria Física por Vídeo (YOLO11n + ByteTrack).",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _validar_sessao_id(sessao_id: str) -> str:
    if not REGEX_SESSAO_ID.match(sessao_id):
        raise HTTPException(status_code=400, detail="Identificador de sessão inválido.")
    return sessao_id


def _caminho_sessao_json(sessao_id: str) -> Path:
    return OUTPUTS_DIR / f"{sessao_id}_sessao.json"


def _salvar_sessao(sessao_id: str, estado: Dict[str, Any]) -> None:
    SESSOES_MEMORIA[sessao_id] = estado
    caminho_json = _caminho_sessao_json(sessao_id)
    serializavel = {
        **estado,
        "dados_rastreamento": {
            str(k): v for k, v in estado["dados_rastreamento"].items()
        },
        "nomes_customizados": {
            str(k): v for k, v in estado["nomes_customizados"].items()
        },
        "ids_ocultos": sorted(int(tid) for tid in estado["ids_ocultos"]),
    }
    caminho_json.write_text(
        json.dumps(serializavel, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _carregar_sessao(sessao_id: str) -> Dict[str, Any]:
    _validar_sessao_id(sessao_id)
    if sessao_id in SESSOES_MEMORIA:
        return SESSOES_MEMORIA[sessao_id]

    caminho_json = _caminho_sessao_json(sessao_id)
    if not caminho_json.is_file():
        raise HTTPException(status_code=404, detail=f"Sessão '{sessao_id}' não encontrada.")

    bruto = json.loads(caminho_json.read_text(encoding="utf-8"))
    estado = {
        **bruto,
        "dados_rastreamento": {
            int(k): v for k, v in bruto.get("dados_rastreamento", {}).items()
        },
        "nomes_customizados": {
            int(k): str(v) for k, v in bruto.get("nomes_customizados", {}).items()
        },
        "ids_ocultos": [int(tid) for tid in bruto.get("ids_ocultos", [])],
    }
    SESSOES_MEMORIA[sessao_id] = estado
    return estado


def _parse_json_opcional(raw_value: Optional[str], nome_campo: str) -> Any:
    if raw_value is None:
        return None
    texto = raw_value.strip()
    if not texto or texto.lower() in ("null", "none", "undefined"):
        return None
    try:
        return json.loads(texto)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Campo '{nome_campo}' deve ser um JSON válido: {exc.msg}",
        ) from exc


def _inspecionar_video(video_path: Path) -> Dict[str, Any]:
    """Valida legibilidade, resolução e duração máxima de 30 segundos do clipe."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise HTTPException(status_code=400, detail="Não foi possível abrir o arquivo de vídeo enviado.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        duracao_seg = (total_frames / fps) if total_frames > 0 else 0.0
    finally:
        cap.release()

    if duracao_seg > MAX_DURACAO_UPLOAD_SEG + 0.5:
        raise HTTPException(
            status_code=400,
            detail=f"Vídeo excede o limite de {int(MAX_DURACAO_UPLOAD_SEG)}s (duração: {duracao_seg:.1f}s).",
        )

    return {
        "fps": fps,
        "largura": largura,
        "altura": altura,
        "duracao_seg": duracao_seg,
    }


def _resolver_caminho_modelo() -> str:
    """Prefere modelo ONNX (ONNX_MODEL_PATH ou backend/models/yolo11n.onnx), senão .pt local."""
    env_onnx = (os.environ.get("ONNX_MODEL_PATH") or "").strip()
    if env_onnx and Path(env_onnx).is_file():
        return env_onnx
    onnx_local = MODELS_DIR / "yolo11n.onnx"
    if onnx_local.is_file():
        return str(onnx_local)
    modelo_local = MODELS_DIR / "yolo11n.pt"
    if modelo_local.is_file():
        return str(modelo_local)
    return "yolo11n.pt"


def _aplicar_customizacoes_metricas(
    metricas_base: List[Dict[str, Any]],
    nomes_customizados: Dict[int, str],
    ids_ocultos_set: set[int],
    filtrar_ocultos: bool = False,
) -> List[Dict[str, Any]]:
    """Aplica nomes customizados e filtro de ocultos sobre o cache cinemático sem recalcular física."""
    resultado: List[Dict[str, Any]] = []
    for base in metricas_base:
        tid = int(base["tracker_id"])
        if filtrar_ocultos and tid in ids_ocultos_set:
            continue
        item = dict(base)
        nome_limpo = (nomes_customizados.get(tid) or "").strip()
        item["Atleta"] = nome_limpo if nome_limpo else f"Atleta #{str(tid).zfill(2)}"
        resultado.append(item)
    return resultado


def _obter_metricas_sessao(
    estado: Dict[str, Any],
    filtrar_ocultos: bool = False,
) -> List[Dict[str, Any]]:
    """Retorna métricas da sessão reutilizando `metricas_cache` (calcula no máximo 1x por sessão)."""
    metricas_base = estado.get("metricas_cache")
    if not isinstance(metricas_base, list):
        metricas_base = processar_telemetria_atletas(
            dados_rastreamento=estado["dados_rastreamento"],
            data_sessao=estado["data"],
            evento=estado["evento"],
            nomes_customizados=None,
            ids_removidos=None,
            duracao_clipe_seg=estado.get("duracao_seg"),
        )
        estado["metricas_cache"] = metricas_base
        sid = estado.get("sessao_id")
        if sid and sid in SESSOES_MEMORIA:
            SESSOES_MEMORIA[sid]["metricas_cache"] = metricas_base
        if sid:
            try:
                _salvar_sessao(str(sid), estado)
            except OSError:
                logger.warning("Não foi possível persistir metricas_cache da sessão %s.", sid)

    nomes_customizados: Dict[int, str] = estado.get("nomes_customizados", {})
    ids_ocultos_set = {int(tid) for tid in estado.get("ids_ocultos", [])}
    return _aplicar_customizacoes_metricas(
        metricas_base=metricas_base,
        nomes_customizados=nomes_customizados,
        ids_ocultos_set=ids_ocultos_set,
        filtrar_ocultos=filtrar_ocultos,
    )


def _montar_atletas_resposta(
    estado: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Monta a tabela completa a partir do cache cinemático preservando IDs ocultos com visivel=False."""
    ids_ocultos_set = {int(tid) for tid in estado["ids_ocultos"]}
    metricas_todos = _obter_metricas_sessao(estado, filtrar_ocultos=False)

    atletas_payload: List[Dict[str, Any]] = []
    for item in metricas_todos:
        tid = int(item["tracker_id"])
        visivel = tid not in ids_ocultos_set
        tag_atual = item["Atleta"]
        registro = {
            "id": tid,
            "tag_atual": tag_atual,
            "visivel": visivel,
            **{col: item[col] for col in COLUNAS_CSV},
        }
        atletas_payload.append(registro)

    return atletas_payload


def _re_renderizar_video_em_segundo_plano(sessao_id: str) -> None:
    """Atualiza o vídeo anotado em disco com os novos nomes/IDs ocultos sem travar o PATCH."""
    with PROCESSAMENTO_LOCK:
        try:
            estado = _carregar_sessao(sessao_id)
            video_original = Path(estado["video_original_path"])
            video_destino = Path(estado["video_anotado_path"])
            video_temp = video_destino.with_name(f"{sessao_id}_anotado_tmp.mp4")

            metricas_ativas = _obter_metricas_sessao(estado, filtrar_ocultos=True)

            renderizar_video_anotado(
                video_path=video_original,
                dados_rastreamento=estado["dados_rastreamento"],
                output_path=video_temp,
                nomes_customizados=estado["nomes_customizados"],
                ids_ocultos=estado["ids_ocultos"],
                max_duracao_seg=MAX_DURACAO_UPLOAD_SEG,
                metricas_cinematicas=metricas_ativas,
            )
            video_temp.replace(video_destino)
        except Exception:
            logger.exception("Falha ao re-renderizar vídeo anotado da sessão %s.", sessao_id)
        finally:
            gc.collect()


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Verificação simples de status do servidor FastAPI."""
    return {
        "status": "ok",
        "service": "5playsports-science",
        "sessoes_ativas": len(SESSOES_MEMORIA),
    }


def _propagacao_cmc_homografia(
    dados_rastreamento: Dict[int, Dict[str, Any]],
    homografia_info: Dict[str, Any],
) -> None:
    """Incorpora alertas de panning/escala (CMC) e confianca_geo em `homografia_info`."""
    confianca_geo = "alta"
    panning_detectado = False
    escala_degradada = False

    for dados in dados_rastreamento.values():
        qualidade = dados.get("qualidade_track") or {}
        if bool(qualidade.get("panning_detectado", False)):
            panning_detectado = True
        if bool(qualidade.get("escala_degradada", False)):
            escala_degradada = True
        cg = str(qualidade.get("confianca_geometrica", "alta") or "alta")
        if cg == "baixa":
            confianca_geo = "baixa"
        elif cg == "indicativa" and confianca_geo != "baixa":
            confianca_geo = "indicativa"

    motivos: List[str] = list(homografia_info.get("motivos") or [])
    if (panning_detectado or escala_degradada) and "panning_ou_escala_com_H_fixa" not in motivos:
        motivos.append("panning_ou_escala_com_H_fixa")
    if confianca_geo != "alta":
        motivo_cg = f"confianca_geo:{confianca_geo}"
        if motivo_cg not in motivos:
            motivos.append(motivo_cg)

    homografia_info["confianca_geometrica"] = confianca_geo
    homografia_info["panning_detectado"] = panning_detectado
    homografia_info["escala_degradada"] = escala_degradada
    homografia_info["motivos"] = motivos
    homografia_info["suspeito"] = bool(
        homografia_info.get("suspeito", False)
        or panning_detectado
        or escala_degradada
        or (confianca_geo != "alta")
    )


def _executar_pipeline_analise(
    sessao_id: str,
    caminho_upload: Path,
    caminho_video_anotado: Path,
    pontos_parsed: Any,
    preset_norm: str,
    dimensoes_parsed: Any,
    data: str,
    evento: str,
    timings_ms: Optional[Dict[str, float]] = None,
    homografia_info: Optional[Dict[str, Any]] = None,
) -> tuple[float, Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    """Executa inspeção, homografia, rastreamento e renderização medindo duration_ms por etapa."""
    etapas = timings_ms if timings_ms is not None else {}

    t0 = time.perf_counter()
    meta_video = _inspecionar_video(caminho_upload)
    info_h: Dict[str, Any] = {}
    matriz_homografia = calcular_homografia(
        pontos_pixel=pontos_parsed,
        preset_medida=preset_norm,
        dimensoes_custom=dimensoes_parsed,
        frame_size=(meta_video["largura"], meta_video["altura"]),
        info_out=info_h,
    )
    if homografia_info is not None:
        homografia_info.clear()
        homografia_info.update(info_h)
    etapas["decode"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    dados_rastreamento = rastrear_atletas(
        video_path=caminho_upload,
        matriz_homografia=matriz_homografia,
        max_duracao_seg=MAX_DURACAO_UPLOAD_SEG,
        model_path=_resolver_caminho_modelo(),
        on_model_loaded=lambda backend: _log_uso_ram(sessao_id, f"apos_carregar_modelo({backend})"),
    )
    gc.collect()
    etapas["onnx_track"] = round((time.perf_counter() - t1) * 1000.0, 1)
    _log_uso_ram(sessao_id, "apos_rastreamento")

    # Propaga sinais de panning/deriva de escala (CMC) do rastreador para o resumo de homografia do job
    if homografia_info is not None:
        _propagacao_cmc_homografia(dados_rastreamento, homografia_info)

    t2 = time.perf_counter()
    duracao_efetiva = meta_video["duracao_seg"]
    if duracao_efetiva <= 0 and dados_rastreamento:
        duracao_efetiva = max(
            d["serie_temporal"][-1][0]
            for d in dados_rastreamento.values()
            if d.get("serie_temporal")
        )

    metricas_iniciais = processar_telemetria_atletas(
        dados_rastreamento=dados_rastreamento,
        data_sessao=data,
        evento=evento,
        duracao_clipe_seg=duracao_efetiva,
    )
    etapas["kinematics"] = round((time.perf_counter() - t2) * 1000.0, 1)

    t3 = time.perf_counter()
    renderizar_video_anotado(
        video_path=caminho_upload,
        dados_rastreamento=dados_rastreamento,
        output_path=caminho_video_anotado,
        max_duracao_seg=MAX_DURACAO_UPLOAD_SEG,
        metricas_cinematicas=metricas_iniciais,
    )
    gc.collect()
    etapas["render"] = round((time.perf_counter() - t3) * 1000.0, 1)
    _log_uso_ram(sessao_id, "apos_renderizacao")

    return duracao_efetiva, dados_rastreamento, metricas_iniciais


@app.post("/api/analisar-video")
async def analisar_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    evento: str = Form("Treino Tático Sub-20"),
    data: str = Form(...),
    preset_medida: str = Form("grande_area"),
    pontos_pixel: Optional[str] = Form(None),
    dimensoes_custom: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Executa o pipeline completo (homografia + tracking + cinemática + vídeo anotado)."""
    job_id = uuid.uuid4().hex[:12]
    job_inicio = time.perf_counter()
    timings_ms: Dict[str, float] = {}
    homografia_info: Dict[str, Any] = {}

    # Limpeza oportunista antes de salvar um novo job
    _executar_limpeza_periodica(forcar=False)
    background_tasks.add_task(_executar_limpeza_periodica, False)

    nome_arquivo = Path(file.filename or "clipe.mp4").name
    extensao = Path(nome_arquivo).suffix.lower() or ".mp4"
    if extensao not in EXTENSOES_VIDEO_PERMITIDAS:
        await file.close()
        _emitir_log_job(job_id, status="rejected", error_code="UNSUPPORTED_MEDIA")
        raise HTTPException(
            status_code=400,
            detail=f"Formato de vídeo não suportado: '{extensao}'.",
        )

    preset_norm = preset_medida.strip().lower().replace("-", "_")
    if preset_norm not in PRESETS_MEDIDAS_CAMPO:
        await file.close()
        _emitir_log_job(job_id, status="rejected", error_code="INVALID_PRESET")
        raise HTTPException(
            status_code=422,
            detail=f"preset_medida inválido. Use: {list(PRESETS_MEDIDAS_CAMPO.keys())}.",
        )

    pontos_parsed = _parse_json_opcional(pontos_pixel, "pontos_pixel")
    dimensoes_parsed = _parse_json_opcional(dimensoes_custom, "dimensoes_custom")

    if not PROCESSAMENTO_LOCK.acquire(blocking=False):
        await file.close()
        _emitir_log_job(
            job_id,
            status="busy",
            error_code="WORKER_BUSY",
            extra={"retry_after_sec": RETRY_AFTER_SEG},
        )
        return JSONResponse(
            status_code=429,
            content={
                "detail": "O servidor já está processando outro vídeo. Aguarde alguns segundos e tente novamente.",
                "error_code": "WORKER_BUSY",
                "retry_after_sec": RETRY_AFTER_SEG,
            },
            headers={"Retry-After": str(RETRY_AFTER_SEG)},
        )

    sessao_id = job_id
    caminho_upload = UPLOADS_DIR / f"{sessao_id}{extensao}"
    caminho_video_anotado = OUTPUTS_DIR / f"{sessao_id}_anotado.mp4"

    try:
        # Garante espaço livre removendo arquivos vencidos (TTL) antes de gravar novo upload
        _executar_limpeza_periodica(forcar=True)
        _log_uso_ram(sessao_id, "antes_upload")
        # Grava o upload em disco em streaming (blocos de 256 KB), respeitando MAX_UPLOAD_MB
        bytes_recebidos = 0
        try:
            with caminho_upload.open("wb") as buffer:
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    bytes_recebidos += len(chunk)
                    if bytes_recebidos > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Arquivo excede o limite máximo de {MAX_UPLOAD_MB:.0f} MB.",
                        )
                    buffer.write(chunk)
        finally:
            await file.close()
        _log_uso_ram(sessao_id, "apos_upload")

        # Executa o processamento pesado em thread separada para manter /health responsivo
        duracao_efetiva, dados_rastreamento, metricas_iniciais = await asyncio.to_thread(
            _executar_pipeline_analise,
            sessao_id,
            caminho_upload,
            caminho_video_anotado,
            pontos_parsed,
            preset_norm,
            dimensoes_parsed,
            data,
            evento,
            timings_ms,
            homografia_info,
        )
    except HTTPException as exc:
        caminho_upload.unlink(missing_ok=True)
        timings_ms["total"] = round((time.perf_counter() - job_inicio) * 1000.0, 1)
        codigo = "PAYLOAD_TOO_LARGE" if exc.status_code == 413 else f"HTTP_{exc.status_code}"
        _emitir_log_job(job_id, status="error", duration_ms=timings_ms, error_code=codigo)
        raise
    except ValueError as exc:
        caminho_upload.unlink(missing_ok=True)
        timings_ms["total"] = round((time.perf_counter() - job_inicio) * 1000.0, 1)
        _emitir_log_job(job_id, status="error", duration_ms=timings_ms, error_code="VALIDATION_ERROR")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        caminho_upload.unlink(missing_ok=True)
        timings_ms["total"] = round((time.perf_counter() - job_inicio) * 1000.0, 1)
        _emitir_log_job(
            job_id,
            status="error",
            duration_ms=timings_ms,
            error_code=type(exc).__name__,
        )
        logger.exception("Erro ao processar vídeo da sessão %s.", sessao_id)
        raise HTTPException(
            status_code=500,
            detail=f"Erro interno no processamento de visão computacional: {exc}",
        ) from exc
    finally:
        PROCESSAMENTO_LOCK.release()
        gc.collect()
        _log_uso_ram(sessao_id, "final_requisicao")

    estado_sessao: Dict[str, Any] = {
        "sessao_id": sessao_id,
        "evento": evento.strip(),
        "data": data.strip(),
        "preset_medida": preset_norm,
        "duracao_seg": duracao_efetiva,
        "video_original_path": str(caminho_upload),
        "video_anotado_path": str(caminho_video_anotado),
        "video_anotado_url": f"/outputs/{caminho_video_anotado.name}",
        "dados_rastreamento": dados_rastreamento,
        "metricas_cache": metricas_iniciais,
        "nomes_customizados": {},
        "ids_ocultos": [],
        "homografia_validacao": homografia_info,
    }
    _salvar_sessao(sessao_id, estado_sessao)

    atletas = _montar_atletas_resposta(estado_sessao)
    timings_ms["total"] = round((time.perf_counter() - job_inicio) * 1000.0, 1)
    _emitir_log_job(
        job_id,
        status="ok",
        duration_ms=timings_ms,
        extra={
            "atletas_validos": len(atletas),
            "duracao_clipe_seg": round(duracao_efetiva, 2),
            "confianca_geo": str(homografia_info.get("confianca_geometrica", "alta")),
            "homografia_suspeita": bool(homografia_info.get("suspeito", False)),
            "homografia_fallback": bool(homografia_info.get("usou_fallback", False)),
            "homografia_motivos": homografia_info.get("motivos", []),
        },
    )
    return {
        "sessao_id": sessao_id,
        "video_anotado_url": estado_sessao["video_anotado_url"],
        "atletas": atletas,
    }


@app.patch("/api/sessao/{sessao_id}/atletas")
def atualizar_atletas_sessao(
    sessao_id: str,
    background_tasks: BackgroundTasks,
    payload: Union[List[AtletaAtualizacao], AtletasPatchWrapper] = Body(...),
) -> Dict[str, Any]:
    """Renomeia tags e oculta/restaura IDs (ex: árbitro/treinador), retornando tabela recalculada."""
    estado = _carregar_sessao(sessao_id)

    itens = payload.atletas if isinstance(payload, AtletasPatchWrapper) else payload
    nomes_customizados: Dict[int, str] = dict(estado.get("nomes_customizados", {}))
    ids_ocultos_set = {int(tid) for tid in estado.get("ids_ocultos", [])}

    for item in itens:
        tid_raw = item.id if item.id is not None else item.tracker_id
        if tid_raw is None:
            continue
        tid = int(tid_raw)

        novo_nome = item.tag_atual if item.tag_atual is not None else item.Atleta
        if novo_nome is not None:
            nome_limpo = novo_nome.strip()
            nome_padrao = f"Atleta #{str(tid).zfill(2)}"
            if nome_limpo and nome_limpo.lower() != nome_padrao.lower():
                nomes_customizados[tid] = nome_limpo
            else:
                nomes_customizados.pop(tid, None)

        if item.visivel is not None:
            if item.visivel:
                ids_ocultos_set.discard(tid)
            else:
                ids_ocultos_set.add(tid)

    estado["nomes_customizados"] = nomes_customizados
    estado["ids_ocultos"] = sorted(ids_ocultos_set)
    _salvar_sessao(sessao_id, estado)

    if background_tasks is not None:
        background_tasks.add_task(_re_renderizar_video_em_segundo_plano, sessao_id)

    atletas = _montar_atletas_resposta(estado)
    return {
        "sessao_id": sessao_id,
        "video_anotado_url": estado["video_anotado_url"],
        "atletas": atletas,
    }


@app.get("/api/sessao/{sessao_id}/exportar-csv")
def exportar_csv_sessao(sessao_id: str) -> FileResponse:
    """Gera e retorna o arquivo .csv apenas com atletas visivel == True e 13 colunas exatas."""
    estado = _carregar_sessao(sessao_id)

    atletas_ativos = _obter_metricas_sessao(estado, filtrar_ocultos=True)

    caminho_csv = OUTPUTS_DIR / f"5playsports_science_{sessao_id}.csv"
    gerar_csv(atletas_ativos=atletas_ativos, output_path=caminho_csv)

    return FileResponse(
        path=str(caminho_csv),
        media_type="text/csv",
        filename=f"5playsports_science_{estado['data']}_{sessao_id}.csv",
    )


if __name__ == "__main__":
    import uvicorn

    porta = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=porta)
