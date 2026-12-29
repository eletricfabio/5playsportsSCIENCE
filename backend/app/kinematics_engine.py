"""Motor cinemático e exportação CSV de telemetria física para futebol.

5playsports SCIENCE — Passo 2 de 4:
Consome a saída do módulo `vision_tracker.py` (`rastrear_atletas`), filtra ruídos
de curta duração (< 3.0 segundos), suaviza trajetórias em metros antes da
derivação numérica e calcula exatamente as 13 colunas de carga externa física
para exportação em `.csv`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger("5playsports.kinematics_engine")

try:
    from scipy.signal import savgol_filter as _scipy_savgol_filter
except ImportError:  # Mantém o back-end leve mesmo sem SciPy instalado
    _scipy_savgol_filter = None

# Cabeçalho exato exigido para exportação CSV
COLUNAS_CSV: List[str] = [
    "Atleta",
    "Data",
    "Evento",
    "Duracao_Min",
    "Total_Dist_m",
    "Metros_Min",
    "Max_Speed_kmh",
    "HSR_Dist_m",
    "Sprint_Count",
    "Alta_Int_Pct",
    "Acc_gt3_Count",
    "Dec_lt3_Count",
    "Player_Load_AU",
]

# Limiares fisiológicos e parâmetros cinemáticos padrão (futebol)
MIN_APARICAO_SEG: float = 3.0
MIN_APARICAO_PISO_SEG: float = 1.0
MIN_AMOSTRAS_ABSOLUTAS: int = 3
MIN_AMOSTRAS_BASE: int = 8
MIN_COBERTURA_TEMPORAL: float = 0.45
MIN_COBERTURA_PISO: float = 0.22
MIN_DIST_METRICAS_INTENSIDADE_M: float = 5.0
MIN_DIST_VEL_MAX_M: float = 1.5
# Rejeita saltos fisicamente impossíveis (> 12.0 m/s = 43.2 km/h) em vez de aplicar clamp silencioso em 38.0
LIMIAR_SALTO_MAX_MS: float = 12.0
LIMIAR_SALTO_MAX_KMH: float = LIMIAR_SALTO_MAX_MS * 3.6
# Critério único de estabilidade: >35% mascara alta intensidade; >75% (n>=6) descarta track espúrio
RAZAO_OUTLIERS_MASCARA: float = 0.35
MAX_RAZAO_OUTLIERS_TRACK: float = 0.75
MIN_AMOSTRAS_CHECK_OUTLIER_RATIO: int = 6
LIMIAR_HSR_KMH: float = 19.8
MIN_DURACAO_HSR_SEG: float = 0.60
LIMIAR_SPRINT_KMH: float = 25.2
MIN_DURACAO_SPRINT_SEG: float = 0.80
JANELA_VEL_PICO_SEG: float = 0.65
PERCENTIL_PICO_VEL: float = 98.0
PERCENTIL_PICO_VEL_MASCARADO: float = 80.0
LIMIAR_ACC_MS2: float = 3.0
LIMIAR_DEC_MS2: float = -3.0
MIN_DURACAO_PICO_ACC_SEG: float = 0.20
FATOR_ESCALA_PLAYER_LOAD: float = 0.15
FATOR_IMPULSO_ACC_PL: float = 0.08
FATOR_CARGA_LOCOMOTORA_DIST: float = 0.08
FATOR_CARGA_LOCOMOTORA_HSR: float = 0.14


def _extrair_serie_arrays(
    serie_temporal: Sequence[Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte `serie_temporal` (tuplas ou dicts) em arrays numpy ordenados por tempo."""
    timestamps: List[float] = []
    xs: List[float] = []
    ys: List[float] = []

    for item in serie_temporal:
        if isinstance(item, Mapping):
            t = float(item["timestamp_seg"])
            x = float(item["x_metros"])
            y = float(item["y_metros"])
        else:
            t = float(item[0])
            x = float(item[1])
            y = float(item[2])

        if np.isfinite(t) and np.isfinite(x) and np.isfinite(y):
            timestamps.append(t)
            xs.append(x)
            ys.append(y)

    if not timestamps:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    ordem = np.argsort(timestamps, kind="mergesort")
    t_arr = np.asarray(timestamps, dtype=np.float64)[ordem]
    x_arr = np.asarray(xs, dtype=np.float64)[ordem]
    y_arr = np.asarray(ys, dtype=np.float64)[ordem]

    # Remove timestamps duplicados mantendo a primeira leitura
    _, idx_unicos = np.unique(t_arr, return_index=True)
    idx_unicos.sort()
    return t_arr[idx_unicos], x_arr[idx_unicos], y_arr[idx_unicos]


def _filtrar_saltos_impossiveis(
    timestamps: np.ndarray,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    tracker_id: int,
    limiar_ms: float = LIMIAR_SALTO_MAX_MS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Descarta pontos com salto |Δpos|/dt > limiar_ms em vez de saturar a velocidade."""
    n_brutos = len(timestamps)
    if n_brutos < 2:
        return timestamps, x_raw, y_raw, 0, n_brutos

    indices_validos: List[int] = [0]
    descartados = 0
    max_vel_ms = 0.0
    prev_idx = 0

    for i in range(1, n_brutos):
        dt = float(timestamps[i] - timestamps[prev_idx])
        if dt <= 1e-4:
            descartados += 1
            continue
        dist = float(np.hypot(x_raw[i] - x_raw[prev_idx], y_raw[i] - y_raw[prev_idx]))
        vel_ms = dist / dt
        if not np.isfinite(vel_ms) or vel_ms > limiar_ms:
            descartados += 1
            if np.isfinite(vel_ms) and vel_ms > max_vel_ms:
                max_vel_ms = vel_ms
            continue
        indices_validos.append(i)
        prev_idx = i

    if descartados > 0:
        logger.warning(
            "[OUTLIER] tracker_id=%s descartados=%d/%d max_salto=%.1f km/h (limiar=%.1f km/h)",
            tracker_id,
            descartados,
            n_brutos,
            max_vel_ms * 3.6,
            limiar_ms * 3.6,
        )

    idx = np.asarray(indices_validos, dtype=int)
    return timestamps[idx], x_raw[idx], y_raw[idx], descartados, n_brutos


def _estimar_fps(timestamps: np.ndarray) -> float:
    """Estima a taxa de quadros efetiva a partir do dt real (respeita FRAME_STRIDE)."""
    if len(timestamps) < 2:
        return 30.0
    dts = np.diff(timestamps)
    dts_validos = dts[dts > 1e-4]
    if len(dts_validos) == 0:
        return 30.0
    fps = 1.0 / float(np.median(dts_validos))
    return float(np.clip(fps, 1.0, 120.0))


def _limiares_proporcionais_clipe(
    duracao_clipe_seg: Optional[float],
    min_aparicao_base: float = MIN_APARICAO_SEG,
) -> Tuple[float, float]:
    """Calcula (min_aparicao_efetivo_seg, min_cobertura_efetiva) proporcionais ao clipe.

    - Clipes longos (> 30s): teto em min(min_aparicao_base, 3.0s) e cobertura em 0.45.
    - Clipes curtos (<= 30s): escala proporcional com piso mais permissivo.
    """
    teto_aparicao = min(float(min_aparicao_base), MIN_APARICAO_SEG)
    if duracao_clipe_seg is None or duracao_clipe_seg <= 0:
        return teto_aparicao, MIN_COBERTURA_TEMPORAL

    dur = float(duracao_clipe_seg)
    if dur > 30.0:
        return teto_aparicao, MIN_COBERTURA_TEMPORAL

    min_aparicao_ef = float(np.clip(dur * 0.10, MIN_APARICAO_PISO_SEG, teto_aparicao))
    min_cobertura_ef = float(np.clip(0.20 + 0.25 * (dur / 30.0), MIN_COBERTURA_PISO, MIN_COBERTURA_TEMPORAL))
    return min_aparicao_ef, min_cobertura_ef


def _avaliar_estabilidade_track(
    timestamps: np.ndarray,
    n_brutos: int,
    n_outliers_salto: int,
    duracao_clipe_seg: Optional[float],
    min_aparicao_base: float,
) -> Dict[str, Any]:
    """Ponto único de decisão de estabilidade e persistência de um track."""
    min_aparicao_ef, min_cobertura_ef = _limiares_proporcionais_clipe(
        duracao_clipe_seg=duracao_clipe_seg,
        min_aparicao_base=min_aparicao_base,
    )
    razao_outliers = (n_outliers_salto / float(n_brutos)) if n_brutos > 0 else 0.0
    n_validas = len(timestamps)

    if n_brutos >= MIN_AMOSTRAS_CHECK_OUTLIER_RATIO and razao_outliers > MAX_RAZAO_OUTLIERS_TRACK:
        return {
            "descartar": True,
            "motivo": "instavel",
            "mascarar_intensidade": True,
            "razao_outliers": razao_outliers,
            "min_aparicao_ef": min_aparicao_ef,
            "min_cobertura_ef": min_cobertura_ef,
            "fps": 30.0,
            "n_min_amostras": MIN_AMOSTRAS_BASE,
            "cobertura": 0.0,
            "duracao_aparicao_seg": 0.0,
        }

    if n_validas < MIN_AMOSTRAS_ABSOLUTAS:
        return {
            "descartar": True,
            "motivo": "curto",
            "mascarar_intensidade": True,
            "razao_outliers": razao_outliers,
            "min_aparicao_ef": min_aparicao_ef,
            "min_cobertura_ef": min_cobertura_ef,
            "fps": 30.0,
            "n_min_amostras": MIN_AMOSTRAS_BASE,
            "cobertura": 0.0,
            "duracao_aparicao_seg": 0.0,
        }

    duracao_aparicao_seg = float(timestamps[-1] - timestamps[0])
    if duracao_aparicao_seg < min_aparicao_ef:
        return {
            "descartar": True,
            "motivo": "curto",
            "mascarar_intensidade": True,
            "razao_outliers": razao_outliers,
            "min_aparicao_ef": min_aparicao_ef,
            "min_cobertura_ef": min_cobertura_ef,
            "fps": _estimar_fps(timestamps),
            "n_min_amostras": MIN_AMOSTRAS_BASE,
            "cobertura": 0.0,
            "duracao_aparicao_seg": duracao_aparicao_seg,
        }

    fps = _estimar_fps(timestamps)
    n_min_amostras = max(MIN_AMOSTRAS_BASE, int(round(min_aparicao_ef * fps * min_cobertura_ef)))
    amostras_esperadas = max(2.0, duracao_aparicao_seg * fps + 1.0)
    cobertura = n_validas / amostras_esperadas

    motivos_mascara: List[str] = []
    if n_validas < n_min_amostras or cobertura < min_cobertura_ef:
        motivos_mascara.append("esparso")
    if n_brutos >= MIN_AMOSTRAS_CHECK_OUTLIER_RATIO and razao_outliers > RAZAO_OUTLIERS_MASCARA:
        motivos_mascara.append("outliers")

    return {
        "descartar": False,
        "motivo": ",".join(motivos_mascara) if motivos_mascara else "ok",
        "mascarar_intensidade": bool(motivos_mascara),
        "razao_outliers": razao_outliers,
        "min_aparicao_ef": min_aparicao_ef,
        "min_cobertura_ef": min_cobertura_ef,
        "fps": fps,
        "n_min_amostras": n_min_amostras,
        "cobertura": cobertura,
        "duracao_aparicao_seg": duracao_aparicao_seg,
    }


def _suavizar_sinal_1d(valores: np.ndarray, janela: int, polyorder: int = 2) -> np.ndarray:
    """Aplica filtro Savitzky-Golay (se SciPy disponível) ou média móvel centrada leve."""
    n = len(valores)
    if n < 3:
        return valores.copy()

    # Garante janela ímpar compatível com o comprimento da série
    w = min(janela, n if n % 2 == 1 else n - 1)
    if w < 3:
        return valores.copy()

    if _scipy_savgol_filter is not None and w > polyorder:
        return np.asarray(
            _scipy_savgol_filter(valores, window_length=w, polyorder=polyorder, mode="interp"),
            dtype=np.float64,
        )

    # Fallback leve em Pandas/NumPy: média móvel centrada em duas passadas (aproximação triangular)
    serie = pd.Series(valores, dtype=np.float64)
    passo1 = serie.rolling(window=w, center=True, min_periods=1).mean()
    passo2 = passo1.rolling(window=max(3, w // 2 | 1), center=True, min_periods=1).mean()
    return passo2.to_numpy(dtype=np.float64)


def _mascara_persistencia_minima(
    timestamps: np.ndarray,
    mascara_ativa: np.ndarray,
    duracao_minima_seg: float,
    n_min_amostras: int = 2,
) -> np.ndarray:
    """Mantém apenas trechos contínuos com >= `n_min_amostras` e >= `duracao_minima_seg`."""
    n = len(timestamps)
    resultado = np.zeros(n, dtype=bool)
    if n < 2 or len(mascara_ativa) != n:
        return resultado

    dt_padrao = float(np.median(np.diff(timestamps))) if n > 1 else 0.033
    inicio_idx: Optional[int] = None
    min_n = max(2, int(n_min_amostras))

    for i in range(n):
        ativo = bool(mascara_ativa[i])
        if ativo and inicio_idx is None:
            inicio_idx = i
        elif not ativo and inicio_idx is not None:
            qtd_amostras = i - inicio_idx
            duracao = float(timestamps[i] - timestamps[inicio_idx])
            if qtd_amostras >= min_n and duracao >= duracao_minima_seg:
                resultado[inicio_idx:i] = True
            inicio_idx = None

    if inicio_idx is not None:
        qtd_amostras = n - inicio_idx
        duracao = float(timestamps[-1] - timestamps[inicio_idx]) + max(0.0, dt_padrao)
        if qtd_amostras >= min_n and duracao >= duracao_minima_seg:
            resultado[inicio_idx:n] = True

    return resultado


def _contar_eventos_continuos(
    timestamps: np.ndarray,
    mascara_ativa: np.ndarray,
    duracao_minima_seg: float,
    n_min_amostras: int = 2,
) -> int:
    """Conta entradas contínuas em `mascara_ativa` com >= `n_min_amostras` e >= `duracao_minima_seg`."""
    n = len(timestamps)
    if n < 2 or len(mascara_ativa) != n:
        return 0

    dt_padrao = float(np.median(np.diff(timestamps))) if n > 1 else 0.033
    contagem = 0
    inicio_idx: Optional[int] = None
    min_n = max(2, int(n_min_amostras))

    for i in range(n):
        ativo = bool(mascara_ativa[i])
        if ativo and inicio_idx is None:
            inicio_idx = i
        elif not ativo and inicio_idx is not None:
            qtd_amostras = i - inicio_idx
            duracao = float(timestamps[i] - timestamps[inicio_idx])
            if qtd_amostras >= min_n and duracao >= duracao_minima_seg:
                contagem += 1
            inicio_idx = None

    # Fecha evento caso o atleta termine o clipe ainda dentro da zona alvo
    if inicio_idx is not None:
        qtd_amostras = n - inicio_idx
        duracao = float(timestamps[-1] - timestamps[inicio_idx]) + max(0.0, dt_padrao)
        if qtd_amostras >= min_n and duracao >= duracao_minima_seg:
            contagem += 1

    return contagem


def calcular_metricas_atleta(
    tracker_id: int,
    dados_atleta: Mapping[str, Any],
    data_sessao: str,
    evento: str,
    duracao_clipe_seg: Optional[float] = None,
    nome_customizado: Optional[str] = None,
    min_aparicao_seg: float = MIN_APARICAO_SEG,
    stats: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Calcula as 13 métricas cinemáticas de um único `tracker_id`.

    Retorna `None` se o atleta não atender à persistência mínima de duração,
    quantidade de amostras válidas, cobertura temporal ou estabilidade de tracking.
    """
    serie_temporal = dados_atleta.get("serie_temporal", [])
    timestamps, x_raw, y_raw = _extrair_serie_arrays(serie_temporal)

    # Rejeita saltos fisicamente impossíveis (> 12.0 m/s = 43.2 km/h) antes de suavizar/derivar
    timestamps, x_raw, y_raw, n_outliers_salto, n_brutos = _filtrar_saltos_impossiveis(
        timestamps=timestamps,
        x_raw=x_raw,
        y_raw=y_raw,
        tracker_id=int(tracker_id),
        limiar_ms=LIMIAR_SALTO_MAX_MS,
    )
    if stats is not None:
        stats["outliers_salto"] = stats.get("outliers_salto", 0) + n_outliers_salto

    estabilidade = _avaliar_estabilidade_track(
        timestamps=timestamps,
        n_brutos=n_brutos,
        n_outliers_salto=n_outliers_salto,
        duracao_clipe_seg=duracao_clipe_seg,
        min_aparicao_base=min_aparicao_seg,
    )

    if estabilidade["descartar"]:
        motivo = estabilidade["motivo"]
        if motivo == "instavel":
            logger.warning(
                "[TRACK_DESCARTADO] tracker_id=%s motivo=instavel outliers=%d/%d (%.0f%%)",
                int(tracker_id),
                n_outliers_salto,
                n_brutos,
                estabilidade["razao_outliers"] * 100.0,
            )
            if stats is not None:
                stats["tracks_instaveis"] = stats.get("tracks_instaveis", 0) + 1
        else:
            if stats is not None:
                stats["tracks_curtos"] = stats.get("tracks_curtos", 0) + 1
        return None

    duracao_aparicao_seg = float(estabilidade["duracao_aparicao_seg"])
    fps = float(estabilidade["fps"])
    dt = np.diff(timestamps)
    dt_validos_med = dt[dt > 1e-4]
    dt_mediano = float(np.median(dt_validos_med)) if len(dt_validos_med) > 0 else (1.0 / max(fps, 1.0))

    qualidade_geo = dados_atleta.get("qualidade_track") or {}
    frac_borda = float(qualidade_geo.get("frac_borda", 0.0) or 0.0)
    var_escala_bbox = float(qualidade_geo.get("var_escala_bbox", 1.0) or 1.0)
    escala_degradada_cmc = bool(qualidade_geo.get("escala_degradada", False))
    panning_detectado = bool(qualidade_geo.get("panning_detectado", False))
    confianca_geo = str(qualidade_geo.get("confianca_geometrica", "alta") or "alta")

    motivos_geo: List[str] = []
    if frac_borda >= 0.40:
        motivos_geo.append(f"borda({frac_borda * 100.0:.0f}%)")
    if var_escala_bbox >= 2.2:
        motivos_geo.append(f"escala_bbox({var_escala_bbox:.2f}x)")
    if escala_degradada_cmc:
        motivos_geo.append("escala_cmc_degradada")

    mascarar_por_geo = bool(motivos_geo)
    mascarar_por_estabilidade = bool(estabilidade["mascarar_intensidade"]) or mascarar_por_geo
    if mascarar_por_estabilidade:
        motivo_log = str(estabilidade["motivo"])
        if motivos_geo:
            motivo_geo_str = ",".join(motivos_geo)
            motivo_log = motivo_geo_str if motivo_log == "ok" else f"{motivo_log},{motivo_geo_str}"
        logger.info(
            "[METRICA_MASCARADA] tracker_id=%s motivo=%s confianca_geo=%s panning=%s "
            "amostras=%d (min=%d) cobertura=%.0f%% (min=%.0f%%) outliers=%d/%d fps_ef=%.1f",
            int(tracker_id),
            motivo_log,
            confianca_geo,
            panning_detectado,
            len(timestamps),
            estabilidade["n_min_amostras"],
            estabilidade["cobertura"] * 100.0,
            estabilidade["min_cobertura_ef"] * 100.0,
            n_outliers_salto,
            n_brutos,
            fps,
        )
        if stats is not None:
            stats["tracks_mascarados"] = stats.get("tracks_mascarados", 0) + 1
            if "esparso" in str(estabilidade["motivo"]):
                stats["tracks_esparsos"] = stats.get("tracks_esparsos", 0) + 1
            if mascarar_por_geo:
                stats["tracks_mascarados_geo"] = stats.get("tracks_mascarados_geo", 0) + 1

    # 1. Suavização espacial/temporal curta (EMA + Savitzky-Golay/média móvel centrada)
    ema_span = max(2, min(6, int(round(fps * 0.25))))
    x_ema = pd.Series(x_raw, dtype=np.float64).ewm(span=ema_span, adjust=False).mean().to_numpy(dtype=np.float64)
    y_ema = pd.Series(y_raw, dtype=np.float64).ewm(span=ema_span, adjust=False).mean().to_numpy(dtype=np.float64)

    janela_pos = max(3, int(round(fps * 0.35)) | 1)
    x_suave = _suavizar_sinal_1d(x_ema, janela=janela_pos, polyorder=2)
    y_suave = _suavizar_sinal_1d(y_ema, janela=janela_pos, polyorder=2)

    # Distâncias euclidianas passo a passo sobre a trajetória suavizada com dt real
    dx = np.diff(x_suave)
    dy = np.diff(y_suave)
    dist_passos = np.hypot(dx, dy)

    # Ignora saltos temporais longos (oclusão > 1.0s ou > 5x dt mediano) na velocidade e distância
    max_dt_passo = max(1.0, dt_mediano * 5.0)
    dt_valido = (dt > 1e-4) & (dt <= max_dt_passo)
    vel_passos_ms = np.full_like(dist_passos, np.nan, dtype=np.float64)
    vel_passos_ms[dt_valido] = dist_passos[dt_valido] / dt[dt_valido]

    # Descarta qualquer passo residual acima de 12.0 m/s (sem clamp silencioso em 38.0)
    outliers_pos = np.isfinite(vel_passos_ms) & (vel_passos_ms > LIMIAR_SALTO_MAX_MS)
    dist_passos_validos = dist_passos.copy()
    if np.any(outliers_pos):
        qtd_outliers_vel = int(np.sum(outliers_pos))
        if stats is not None:
            stats["outliers_vel"] = stats.get("outliers_vel", 0) + qtd_outliers_vel
        logger.warning(
            "[OUTLIER_VEL] tracker_id=%s passos_pos_suave=%d max=%.1f km/h descartados (limiar=%.1f km/h)",
            int(tracker_id),
            qtd_outliers_vel,
            float(np.max(vel_passos_ms[outliers_pos])) * 3.6,
            LIMIAR_SALTO_MAX_KMH,
        )
        vel_passos_ms[outliers_pos] = np.nan
        dist_passos_validos[outliers_pos] = 0.0
    dist_passos_validos[~dt_valido] = 0.0

    vel_serie = pd.Series(np.concatenate([[vel_passos_ms[0]], vel_passos_ms]), dtype=np.float64)
    vel_ms_bruta = vel_serie.interpolate(method="linear", limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
    vel_ms_bruta = np.maximum(0.0, vel_ms_bruta)

    janela_vel = max(3, int(round(fps * 0.45)) | 1)
    vel_ms_suave = np.maximum(0.0, _suavizar_sinal_1d(vel_ms_bruta, janela=janela_vel, polyorder=2))
    vel_kmh_suave = vel_ms_suave * 3.6

    # Componentes de velocidade e aceleração 2D para métricas inerciais e Player Load
    vx_raw = np.gradient(x_suave, timestamps)
    vy_raw = np.gradient(y_suave, timestamps)
    vx_suave = _suavizar_sinal_1d(vx_raw, janela=janela_vel, polyorder=2)
    vy_suave = _suavizar_sinal_1d(vy_raw, janela=janela_vel, polyorder=2)

    janela_acc = max(3, int(round(fps * 0.30)) | 1)
    ax_suave = np.clip(_suavizar_sinal_1d(np.gradient(vx_suave, timestamps), janela=janela_acc, polyorder=2), -8.0, 8.0)
    ay_suave = np.clip(_suavizar_sinal_1d(np.gradient(vy_suave, timestamps), janela=janela_acc, polyorder=2), -8.0, 8.0)

    # Derivada da velocidade escalar suavizada -> aceleração/desaceleração linear (m/s²)
    acc_ms2_bruta = np.gradient(vel_ms_suave, timestamps)
    acc_ms2_suave = np.clip(_suavizar_sinal_1d(acc_ms2_bruta, janela=janela_acc, polyorder=2), -8.0, 8.0)

    # 2. Cálculo das 13 colunas exatas
    # Duracao_Min reflete a duração efetiva observada do track (limitada à duração do clipe, se informada)
    if duracao_clipe_seg is not None and duracao_clipe_seg > 0:
        duracao_efetiva_seg = min(duracao_aparicao_seg, float(duracao_clipe_seg))
    else:
        duracao_efetiva_seg = duracao_aparicao_seg
    duracao_efetiva_seg = max(duracao_efetiva_seg, 1e-3)
    duracao_min = round(duracao_efetiva_seg / 60.0, 2)

    total_dist_m = float(np.sum(dist_passos_validos))
    metros_min = (total_dist_m / duracao_efetiva_seg) * 60.0

    # Max_Speed_kmh com filtro de velocidade sustentada (mais conservador quando track é mascarado)
    if total_dist_m < MIN_DIST_VEL_MAX_M:
        max_speed_kmh = 0.0
    else:
        n_janela_pico = min(len(vel_kmh_suave), max(3, int(round(fps * JANELA_VEL_PICO_SEG))))
        vel_sustentada = (
            pd.Series(vel_kmh_suave, dtype=np.float64)
            .rolling(window=n_janela_pico, center=True, min_periods=n_janela_pico)
            .mean()
            .dropna()
            .to_numpy(dtype=np.float64)
        )
        max_janela_kmh = float(np.max(vel_sustentada)) if len(vel_sustentada) > 0 else float(np.max(vel_kmh_suave))
        pct_alvo = PERCENTIL_PICO_VEL_MASCARADO if mascarar_por_estabilidade else PERCENTIL_PICO_VEL
        p_robusto_kmh = float(np.percentile(vel_kmh_suave, pct_alvo))
        max_speed_kmh = min(max_janela_kmh, p_robusto_kmh)

    # HSR_Dist_m e Sprint_Count exigem estabilidade, distância mínima e persistência temporal sustentada
    n_min_hsr = max(2, int(round(fps * MIN_DURACAO_HSR_SEG)))
    n_min_sprint = max(2, int(round(fps * MIN_DURACAO_SPRINT_SEG)))
    n_min_acc = max(2, int(round(fps * MIN_DURACAO_PICO_ACC_SEG)))

    dist_baixa = total_dist_m < MIN_DIST_METRICAS_INTENSIDADE_M
    if dist_baixa and stats is not None:
        stats["tracks_dist_baixa"] = stats.get("tracks_dist_baixa", 0) + 1

    if mascarar_por_estabilidade or dist_baixa:
        hsr_dist_m = 0.0
        sprint_count = 0
        alta_int_pct = 0.0
    else:
        mascara_hsr_sustentada = _mascara_persistencia_minima(
            timestamps=timestamps,
            mascara_ativa=vel_kmh_suave >= LIMIAR_HSR_KMH,
            duracao_minima_seg=MIN_DURACAO_HSR_SEG,
            n_min_amostras=n_min_hsr,
        )
        vel_kmh_passos = 0.5 * (vel_kmh_suave[:-1] + vel_kmh_suave[1:])
        mascara_hsr_passos = (
            mascara_hsr_sustentada[:-1]
            & mascara_hsr_sustentada[1:]
            & (vel_kmh_passos >= LIMIAR_HSR_KMH)
        )
        hsr_dist_m = min(float(np.sum(dist_passos_validos[mascara_hsr_passos])), total_dist_m)

        sprint_count = _contar_eventos_continuos(
            timestamps=timestamps,
            mascara_ativa=vel_kmh_suave >= LIMIAR_SPRINT_KMH,
            duracao_minima_seg=MIN_DURACAO_SPRINT_SEG,
            n_min_amostras=n_min_sprint,
        )

        # Alta_Int_Pct: (HSR_Dist_m / Total_Dist_m) * 100 garantido consistente com HSR_Dist_m
        alta_int_pct = float(np.clip((hsr_dist_m / total_dist_m) * 100.0, 0.0, 100.0))

    total_dist_round = round(total_dist_m, 1)
    hsr_dist_round = min(round(hsr_dist_m, 1), total_dist_round)
    if hsr_dist_round <= 0.0:
        alta_int_pct = 0.0
    elif round(alta_int_pct, 1) == 0.0:
        alta_int_pct = 0.1
    else:
        alta_int_pct = min(round(alta_int_pct, 1), 100.0)

    # Acc_gt3_Count e Dec_lt3_Count: mascarados quando o track é esparso/instável
    if mascarar_por_estabilidade:
        acc_gt3_count = 0
        dec_lt3_count = 0
    else:
        acc_gt3_count = _contar_eventos_continuos(
            timestamps=timestamps,
            mascara_ativa=acc_ms2_suave > LIMIAR_ACC_MS2,
            duracao_minima_seg=MIN_DURACAO_PICO_ACC_SEG,
            n_min_amostras=n_min_acc,
        )
        dec_lt3_count = _contar_eventos_continuos(
            timestamps=timestamps,
            mascara_ativa=acc_ms2_suave < LIMIAR_DEC_MS2,
            duracao_minima_seg=MIN_DURACAO_PICO_ACC_SEG,
            n_min_amostras=n_min_acc,
        )

    # Player_Load_AU: variação inercial 2D + impulso de acelerações/frenagens + carga locomotora (distância/HSR)
    jerk_2d = np.hypot(np.diff(ax_suave), np.diff(ay_suave)) if len(timestamps) >= 2 else np.empty(0, dtype=np.float64)
    acc_abs_passos = 0.5 * (np.abs(acc_ms2_suave[:-1]) + np.abs(acc_ms2_suave[1:]))
    impulso_acc = float(np.sum(acc_abs_passos[dt_valido] * dt[dt_valido])) if np.any(dt_valido) else 0.0

    pl_inercial = float(np.sum(jerk_2d)) * FATOR_ESCALA_PLAYER_LOAD
    pl_aceleracao = impulso_acc * FATOR_IMPULSO_ACC_PL
    pl_locomotor = (total_dist_m * FATOR_CARGA_LOCOMOTORA_DIST) + (hsr_dist_m * FATOR_CARGA_LOCOMOTORA_HSR)
    player_load_au = pl_inercial + pl_aceleracao + pl_locomotor

    if alta_int_pct > 85.0 or metros_min > 260.0:
        logger.warning(
            "[ALERTA_CALIBRACAO] tracker_id=%s dur=%.1fs dist=%.1fm hsr=%.1fm (%.1f%%) "
            "vmax=%.1fkm/h m/min=%.1f pl=%.1f (verifique homografia/escala)",
            int(tracker_id),
            duracao_efetiva_seg,
            total_dist_round,
            hsr_dist_round,
            alta_int_pct,
            max_speed_kmh,
            metros_min,
            player_load_au,
        )

    nome_limpo = (nome_customizado or "").strip()
    nome_atleta = nome_limpo if nome_limpo else f"Atleta #{str(int(tracker_id)).zfill(2)}"

    return {
        "tracker_id": int(tracker_id),
        "Atleta": nome_atleta,
        "Data": str(data_sessao).strip(),
        "Evento": str(evento).strip(),
        "Duracao_Min": round(duracao_min, 2),
        "Total_Dist_m": total_dist_round,
        "Metros_Min": round(metros_min, 1),
        "Max_Speed_kmh": round(max_speed_kmh, 1),
        "HSR_Dist_m": hsr_dist_round,
        "Sprint_Count": int(sprint_count),
        "Alta_Int_Pct": round(alta_int_pct, 1),
        "Acc_gt3_Count": int(acc_gt3_count),
        "Dec_lt3_Count": int(dec_lt3_count),
        "Player_Load_AU": round(player_load_au, 1),
    }


def processar_telemetria_atletas(
    dados_rastreamento: Mapping[int, Mapping[str, Any]],
    data_sessao: str,
    evento: str,
    nomes_customizados: Optional[Mapping[Union[int, str], str]] = None,
    ids_removidos: Optional[Iterable[Union[int, str]]] = None,
    duracao_clipe_seg: Optional[float] = None,
    min_aparicao_seg: float = MIN_APARICAO_SEG,
) -> List[Dict[str, Any]]:
    """Processa todos os atletas rastreados pelo `vision_tracker.py` para tabela e CSV.

    Filtra automaticamente:
    - IDs marcados como removidos/ocultos pelo usuário (`ids_removidos`)
    - Ruídos de detecção com baixa duração, poucas amostras/cobertura ou instabilidade de homografia
    """
    removidos_set: Set[int] = {int(tid) for tid in (ids_removidos or [])}
    nomes_map: Dict[int, str] = {
        int(k): str(v) for k, v in (nomes_customizados or {}).items()
    }

    # Infere a duração global do clipe caso não tenha sido explicitamente informada
    duracao_global = duracao_clipe_seg
    if duracao_global is None or duracao_global <= 0:
        max_ts = 0.0
        for dados in dados_rastreamento.values():
            ts, _, _ = _extrair_serie_arrays(dados.get("serie_temporal", []))
            if len(ts) > 0:
                max_ts = max(max_ts, float(ts[-1]))
        duracao_global = max_ts if max_ts > 0 else None

    stats: Dict[str, int] = {
        "tracks_curtos": 0,
        "tracks_esparsos": 0,
        "tracks_instaveis": 0,
        "tracks_mascarados": 0,
        "tracks_mascarados_geo": 0,
        "tracks_dist_baixa": 0,
        "outliers_salto": 0,
        "outliers_vel": 0,
    }
    confianca_global = "alta"
    for dados in dados_rastreamento.values():
        qg = dados.get("qualidade_track") or {}
        cg = str(qg.get("confianca_geometrica", "alta") or "alta")
        if cg == "baixa":
            confianca_global = "baixa"
            break
        if cg == "indicativa":
            confianca_global = "indicativa"

    tabela: List[Dict[str, Any]] = []
    for tid_raw, dados in sorted(dados_rastreamento.items(), key=lambda kv: int(kv[0])):
        tid = int(tid_raw)
        if tid in removidos_set:
            continue

        metricas = calcular_metricas_atleta(
            tracker_id=tid,
            dados_atleta=dados,
            data_sessao=data_sessao,
            evento=evento,
            duracao_clipe_seg=duracao_global,
            nome_customizado=nomes_map.get(tid),
            min_aparicao_seg=min_aparicao_seg,
            stats=stats,
        )
        if metricas is not None:
            tabela.append(metricas)

    logger.info(
        "[TELEMETRIA_RESUMO] tracks_entrada=%d tracks_validos=%d tracks_curtos=%d "
        "tracks_esparsos=%d tracks_instaveis=%d tracks_mascarados=%d "
        "tracks_mascarados_geo=%d tracks_dist_baixa=%d "
        "outliers_salto=%d outliers_vel=%d confianca_geo=%s",
        len(dados_rastreamento),
        len(tabela),
        stats["tracks_curtos"],
        stats["tracks_esparsos"],
        stats["tracks_instaveis"],
        stats["tracks_mascarados"],
        stats["tracks_mascarados_geo"],
        stats["tracks_dist_baixa"],
        stats["outliers_salto"],
        stats["outliers_vel"],
        confianca_global,
    )

    return tabela


def gerar_csv(
    atletas_ativos: Sequence[Mapping[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    ids_removidos: Optional[Iterable[Union[int, str]]] = None,
) -> Union[Path, str]:
    """Gera a planilha `.csv` apenas com os atletas ativos e as 13 colunas exatas.

    Args:
        atletas_ativos: Lista de dicionários retornada por `processar_telemetria_atletas`
            (cada item contendo as 13 chaves de `COLUNAS_CSV`).
        output_path: Caminho de destino do arquivo `.csv`. Se `None`, retorna a string CSV.
        ids_removidos: IDs opcionais marcados como removidos/ocultos para filtragem adicional.

    Returns:
        `Path` do arquivo salvo se `output_path` for informado, ou `str` CSV caso contrário.
    """
    removidos_set: Set[int] = {int(tid) for tid in (ids_removidos or [])}

    linhas_filtradas: List[Dict[str, Any]] = []
    for atleta in atletas_ativos:
        tid = atleta.get("tracker_id")
        if tid is not None and int(tid) in removidos_set:
            continue
        if atleta.get("removido") is True or atleta.get("excluded") is True:
            continue

        linha = {col: atleta.get(col, "") for col in COLUNAS_CSV}
        linhas_filtradas.append(linha)

    df = pd.DataFrame(linhas_filtradas, columns=COLUNAS_CSV)

    if output_path is not None:
        destino = Path(output_path)
        destino.parent.mkdir(parents=True, exist_ok=True)
        # UTF-8 com BOM garante abertura correta de acentos no Excel
        df.to_csv(destino, index=False, encoding="utf-8-sig")
        return destino

    return df.to_csv(index=False)
