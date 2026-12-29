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
# Rejeita saltos fisicamente impossíveis (> 12.0 m/s = 43.2 km/h) em vez de aplicar clamp silencioso em 38.0
LIMIAR_SALTO_MAX_MS: float = 12.0
LIMIAR_SALTO_MAX_KMH: float = LIMIAR_SALTO_MAX_MS * 3.6
LIMIAR_HSR_KMH: float = 19.8
LIMIAR_SPRINT_KMH: float = 25.2
MIN_DURACAO_SPRINT_SEG: float = 0.8
LIMIAR_ACC_MS2: float = 3.0
LIMIAR_DEC_MS2: float = -3.0
MIN_DURACAO_PICO_ACC_SEG: float = 0.15
FATOR_ESCALA_PLAYER_LOAD: float = 0.15
FATOR_CARGA_LOCOMOTORA_DIST: float = 0.02
FATOR_CARGA_LOCOMOTORA_HSR: float = 0.03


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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Descarta pontos com salto |Δpos|/dt > limiar_ms em vez de saturar a velocidade."""
    if len(timestamps) < 2:
        return timestamps, x_raw, y_raw

    indices_validos: List[int] = [0]
    descartados = 0
    max_vel_ms = 0.0
    prev_idx = 0

    for i in range(1, len(timestamps)):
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
            len(timestamps),
            max_vel_ms * 3.6,
            limiar_ms * 3.6,
        )

    idx = np.asarray(indices_validos, dtype=int)
    return timestamps[idx], x_raw[idx], y_raw[idx]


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


def _contar_eventos_continuos(
    timestamps: np.ndarray,
    mascara_ativa: np.ndarray,
    duracao_minima_seg: float,
) -> int:
    """Conta entradas contínuas em `mascara_ativa` que sustentam >= `duracao_minima_seg`."""
    n = len(timestamps)
    if n < 2 or len(mascara_ativa) != n:
        return 0

    dt_padrao = float(np.median(np.diff(timestamps))) if n > 1 else 0.033
    contagem = 0
    inicio_idx: Optional[int] = None

    for i in range(n):
        ativo = bool(mascara_ativa[i])
        if ativo and inicio_idx is None:
            inicio_idx = i
        elif not ativo and inicio_idx is not None:
            # Duração vai do início do evento até o timestamp do último frame ativo + 1 passo
            duracao = float(timestamps[i] - timestamps[inicio_idx])
            if duracao >= duracao_minima_seg:
                contagem += 1
            inicio_idx = None

    # Fecha evento caso o atleta termine o clipe ainda dentro da zona alvo
    if inicio_idx is not None:
        duracao = float(timestamps[-1] - timestamps[inicio_idx]) + max(0.0, dt_padrao)
        if duracao >= duracao_minima_seg:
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
) -> Optional[Dict[str, Any]]:
    """Calcula as 13 métricas cinemáticas de um único `tracker_id`.

    Retorna `None` se o atleta tiver menos de `min_aparicao_seg` segundos de aparição
    (filtro de ruído de detecção).
    """
    serie_temporal = dados_atleta.get("serie_temporal", [])
    timestamps, x_raw, y_raw = _extrair_serie_arrays(serie_temporal)

    # Rejeita saltos fisicamente impossíveis (> 12.0 m/s = 43.2 km/h) antes de suavizar/derivar
    timestamps, x_raw, y_raw = _filtrar_saltos_impossiveis(
        timestamps=timestamps,
        x_raw=x_raw,
        y_raw=y_raw,
        tracker_id=int(tracker_id),
        limiar_ms=LIMIAR_SALTO_MAX_MS,
    )

    if len(timestamps) < 2:
        return None

    duracao_aparicao_seg = float(timestamps[-1] - timestamps[0])
    if duracao_aparicao_seg < min_aparicao_seg:
        return None

    fps = _estimar_fps(timestamps)

    # 1. Suavização espacial/temporal curta (EMA + Savitzky-Golay/média móvel centrada)
    ema_span = max(2, min(5, int(round(fps * 0.25))))
    x_ema = pd.Series(x_raw, dtype=np.float64).ewm(span=ema_span, adjust=False).mean().to_numpy(dtype=np.float64)
    y_ema = pd.Series(y_raw, dtype=np.float64).ewm(span=ema_span, adjust=False).mean().to_numpy(dtype=np.float64)

    janela_pos = max(3, int(round(fps * 0.30)) | 1)
    x_suave = _suavizar_sinal_1d(x_ema, janela=janela_pos, polyorder=2)
    y_suave = _suavizar_sinal_1d(y_ema, janela=janela_pos, polyorder=2)

    # Distâncias euclidianas passo a passo sobre a trajetória suavizada com dt real
    dt = np.diff(timestamps)
    dx = np.diff(x_suave)
    dy = np.diff(y_suave)
    dist_passos = np.hypot(dx, dy)

    vel_passos_ms = np.full_like(dist_passos, np.nan, dtype=np.float64)
    dt_valido = dt > 1e-4
    vel_passos_ms[dt_valido] = dist_passos[dt_valido] / dt[dt_valido]

    # Descarta qualquer passo residual acima de 12.0 m/s (sem clamp silencioso em 38.0)
    outliers_pos = np.isfinite(vel_passos_ms) & (vel_passos_ms > LIMIAR_SALTO_MAX_MS)
    dist_passos_validos = dist_passos.copy()
    if np.any(outliers_pos):
        logger.warning(
            "[OUTLIER_VEL] tracker_id=%s passos_pos_suave=%d max=%.1f km/h descartados (limiar=%.1f km/h)",
            int(tracker_id),
            int(np.sum(outliers_pos)),
            float(np.max(vel_passos_ms[outliers_pos])) * 3.6,
            LIMIAR_SALTO_MAX_KMH,
        )
        vel_passos_ms[outliers_pos] = np.nan
        dist_passos_validos[outliers_pos] = 0.0
    dist_passos_validos[~dt_valido] = 0.0

    vel_serie = pd.Series(np.concatenate([[vel_passos_ms[0]], vel_passos_ms]), dtype=np.float64)
    vel_ms_bruta = vel_serie.interpolate(method="linear", limit_direction="both").fillna(0.0).to_numpy(dtype=np.float64)
    vel_ms_bruta = np.maximum(0.0, vel_ms_bruta)

    janela_vel = max(3, int(round(fps * 0.30)) | 1)
    vel_ms_suave = np.maximum(0.0, _suavizar_sinal_1d(vel_ms_bruta, janela=janela_vel, polyorder=2))
    vel_kmh_suave = vel_ms_suave * 3.6

    # Componentes de velocidade e aceleração 2D para métricas inerciais e Player Load
    vx_raw = np.gradient(x_suave, timestamps)
    vy_raw = np.gradient(y_suave, timestamps)
    vx_suave = _suavizar_sinal_1d(vx_raw, janela=janela_vel, polyorder=2)
    vy_suave = _suavizar_sinal_1d(vy_raw, janela=janela_vel, polyorder=2)

    janela_acc = max(3, int(round(fps * 0.25)) | 1)
    ax_suave = np.clip(_suavizar_sinal_1d(np.gradient(vx_suave, timestamps), janela=janela_acc, polyorder=2), -8.0, 8.0)
    ay_suave = np.clip(_suavizar_sinal_1d(np.gradient(vy_suave, timestamps), janela=janela_acc, polyorder=2), -8.0, 8.0)

    # Derivada da velocidade escalar suavizada -> aceleração/desaceleração linear (m/s²)
    acc_ms2_bruta = np.gradient(vel_ms_suave, timestamps)
    acc_ms2_suave = np.clip(_suavizar_sinal_1d(acc_ms2_bruta, janela=janela_acc, polyorder=2), -8.0, 8.0)

    # 2. Cálculo das 13 colunas exatas
    duracao_ref_seg = float(duracao_clipe_seg) if duracao_clipe_seg and duracao_clipe_seg > 0 else duracao_aparicao_seg
    duracao_min = round(duracao_ref_seg / 60.0, 2)

    total_dist_m = float(np.sum(dist_passos_validos))
    metros_min = (total_dist_m / duracao_ref_seg) * 60.0 if duracao_ref_seg > 0 else 0.0
    max_speed_kmh = float(np.max(vel_kmh_suave))

    # HSR_Dist_m: distância percorrida com velocidade >= 19.8 km/h (usando mesmos passos válidos)
    vel_kmh_passos = 0.5 * (vel_kmh_suave[:-1] + vel_kmh_suave[1:])
    mascara_hsr_passos = vel_kmh_passos >= LIMIAR_HSR_KMH
    hsr_dist_m = float(np.sum(dist_passos_validos[mascara_hsr_passos]))

    # Alta_Int_Pct: (HSR_Dist_m / Total_Dist_m) * 100 garantido consistente com HSR_Dist_m
    alta_int_pct = float(np.clip((hsr_dist_m / total_dist_m) * 100.0, 0.0, 100.0)) if total_dist_m > 0 else 0.0
    if round(hsr_dist_m, 1) > 0.0 and round(alta_int_pct, 1) == 0.0:
        alta_int_pct = 0.1

    # Sprint_Count: entradas contínuas (>= 0.8s) com velocidade >= 25.2 km/h
    sprint_count = _contar_eventos_continuos(
        timestamps=timestamps,
        mascara_ativa=vel_kmh_suave >= LIMIAR_SPRINT_KMH,
        duracao_minima_seg=MIN_DURACAO_SPRINT_SEG,
    )

    # Acc_gt3_Count e Dec_lt3_Count: picos contínuos > 3.0 m/s² e < -3.0 m/s²
    acc_gt3_count = _contar_eventos_continuos(
        timestamps=timestamps,
        mascara_ativa=acc_ms2_suave > LIMIAR_ACC_MS2,
        duracao_minima_seg=MIN_DURACAO_PICO_ACC_SEG,
    )
    dec_lt3_count = _contar_eventos_continuos(
        timestamps=timestamps,
        mascara_ativa=acc_ms2_suave < LIMIAR_DEC_MS2,
        duracao_minima_seg=MIN_DURACAO_PICO_ACC_SEG,
    )

    # Player_Load_AU: carga inercial (variação vetorial de aceleração 2D) + carga locomotora (distância/HSR)
    jerk_2d = np.hypot(np.diff(ax_suave), np.diff(ay_suave)) if len(timestamps) >= 2 else np.empty(0, dtype=np.float64)
    pl_inercial = float(np.sum(jerk_2d)) * FATOR_ESCALA_PLAYER_LOAD
    pl_locomotor = (total_dist_m * FATOR_CARGA_LOCOMOTORA_DIST) + (hsr_dist_m * FATOR_CARGA_LOCOMOTORA_HSR)
    player_load_au = pl_inercial + pl_locomotor

    nome_limpo = (nome_customizado or "").strip()
    nome_atleta = nome_limpo if nome_limpo else f"Atleta #{str(int(tracker_id)).zfill(2)}"

    return {
        "tracker_id": int(tracker_id),
        "Atleta": nome_atleta,
        "Data": str(data_sessao).strip(),
        "Evento": str(evento).strip(),
        "Duracao_Min": round(duracao_min, 2),
        "Total_Dist_m": round(total_dist_m, 1),
        "Metros_Min": round(metros_min, 1),
        "Max_Speed_kmh": round(max_speed_kmh, 1),
        "HSR_Dist_m": round(hsr_dist_m, 1),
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
    - Ruídos de detecção com menos de 3 segundos de aparição (`min_aparicao_seg`)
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
        )
        if metricas is not None:
            tabela.append(metricas)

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
