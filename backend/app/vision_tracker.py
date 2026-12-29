"""Módulo de calibração espacial (homografia) e rastreamento de atletas.

5playsports SCIENCE — Passo 1:
- Presets reais de campo para projeção em metros.
- Homografia perspectiva (cv2.getPerspectiveTransform) com fallback automático.
- Rastreamento frame a frame com Ultralytics YOLO11n (classe person) + Supervision ByteTrack.
- Compensação simples de movimento panorâmico via Optical Flow (vídeos estilo Veo Cam, máx. 26s).
- Série temporal e velocidades instantâneas suavizadas por tracker_id.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd

logger = logging.getLogger("5playsports.vision_tracker")

# Presets de medidas reais do campo (largura_m, altura_m) para homografia
PRESETS_MEDIDAS_CAMPO: Dict[str, Optional[Tuple[float, float]]] = {
    "grande_area": (40.3, 16.5),
    "meio_campo": (52.5, 68.0),
    "personalizado": None,
}

# Limite padrão de duração dos clipes (Veo Cam / vídeos curtos)
MAX_DURACAO_VIDEO_SEG: float = 26.0
# Limiar físico para rejeitar saltos espúrios de homografia/tracking (> 12.0 m/s = 43.2 km/h)
LIMIAR_SALTO_MAX_MS: float = 12.0
LIMIAR_SALTO_MAX_KMH: float = LIMIAR_SALTO_MAX_MS * 3.6
# Pré-filtro permissivo apenas para descartar fragmentos claramente espúrios
# (critério consolidado de estabilidade e persistência fica em kinematics_engine.py)
MIN_DURACAO_TRACK_SEG: float = 0.60
MIN_AMOSTRAS_TRACK: int = 3
MAX_RAZAO_OUTLIERS_TRACK: float = 0.85
MIN_AMOSTRAS_CHECK_OUTLIER_RATIO: int = 6
JANELA_VEL_SUSTENTADA_SEG: float = 0.60
# Limiares leves de CMC (panning lateral / deriva de escala) sem buffers extras
PAN_FRAME_LIMIAR_FRAC_LARGURA: float = 0.008  # >=0.8% da largura por frame amostrado
PAN_ACUM_LIMIAR_INDICATIVO: float = 0.12     # >=12% da largura acumulado no clipe
PAN_ACUM_LIMIAR_DEGRADADO: float = 0.25      # >=25% da largura -> confiança geométrica baixa
ESCALA_VARIACAO_LIMIAR_PCT: float = 8.0      # >=8% de variação de escala acumulada


def _normalizar_nome_preset(preset_medida: str) -> str:
    """Normaliza aliases de preset (ex: 'grande-area' -> 'grande_area')."""
    chave = str(preset_medida or "grande_area").strip().lower().replace("-", "_")
    if chave in ("society", "custom", "campo_reduzido"):
        return "personalizado"
    return chave


def _resolver_dimensoes_reais(
    preset_medida: str,
    dimensoes_custom: Optional[Sequence[float]] = None,
) -> Tuple[float, float]:
    """Resolve (largura_m, altura_m) reais a partir do preset ou dimensões customizadas."""
    chave = _normalizar_nome_preset(preset_medida)
    if chave not in PRESETS_MEDIDAS_CAMPO:
        raise ValueError(
            f"Preset de medida inválido: '{preset_medida}'. "
            f"Valores aceitos: {list(PRESETS_MEDIDAS_CAMPO.keys())}."
        )

    if chave == "personalizado":
        if dimensoes_custom is None or len(dimensoes_custom) != 2:
            logger.warning(
                "Preset 'personalizado' sem dimensoes_custom válidas; "
                "aplicando fallback padrão (30.0m x 50.0m)."
            )
            return (30.0, 50.0)
        largura_m = float(dimensoes_custom[0])
        altura_m = float(dimensoes_custom[1])
        if not np.isfinite(largura_m) or not np.isfinite(altura_m) or largura_m <= 0 or altura_m <= 0:
            raise ValueError(
                f"Dimensões customizadas devem ser positivas e finitas, recebido: {dimensoes_custom}."
            )
        return (largura_m, altura_m)

    medidas = PRESETS_MEDIDAS_CAMPO[chave]
    assert medidas is not None
    return (float(medidas[0]), float(medidas[1]))


def _pontos_fallback_canonicos(frame_size: Tuple[int, int] = (1920, 1080)) -> np.ndarray:
    """Gera 4 pontos trapezoidais automáticos compatíveis com câmera elevada lateral (Veo Cam)."""
    largura_px = max(float(frame_size[0]), 640.0)
    altura_px = max(float(frame_size[1]), 360.0)
    return np.array(
        [
            [0.20 * largura_px, 0.35 * altura_px],  # P1: superior esquerdo
            [0.80 * largura_px, 0.35 * altura_px],  # P2: superior direito
            [0.92 * largura_px, 0.85 * altura_px],  # P3: inferior direito
            [0.08 * largura_px, 0.85 * altura_px],  # P4: inferior esquerdo
        ],
        dtype=np.float32,
    )


def _segmentos_se_cruzam(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> bool:
    """Verifica se os segmentos ab e cd se cruzam estritamente (arestas cruzadas)."""
    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _ordenar_quatro_pontos_horario(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 pontos em [sup-esq, sup-dir, inf-dir, inf-esq] caso estejam fora de ordem."""
    soma = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    sup_esq = pts[np.argmin(soma)]
    inf_dir = pts[np.argmax(soma)]
    sup_dir = pts[np.argmin(diff)]
    inf_esq = pts[np.argmax(diff)]
    return np.array([sup_esq, sup_dir, inf_dir, inf_esq], dtype=np.float32)


def _quadrilatero_valido(pts: np.ndarray, area_minima_px2: float = 100.0) -> bool:
    """Verifica se os 4 pontos formam um quadrilátero convexo não degenerado."""
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return False
    hull = cv2.convexHull(pts)
    if len(hull) < 4:
        return False
    area = float(cv2.contourArea(hull))
    return area >= area_minima_px2


def validar_geometria_homografia(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    frame_size: Tuple[int, int] = (1920, 1080),
    area_minima_px2: float = 100.0,
) -> Dict[str, Any]:
    """Valida geometria de calibração de 4 pontos (área, colinearidade, cruzamento, proporção e reprojeção)."""
    largura_px = max(float(frame_size[0]), 1.0)
    altura_px = max(float(frame_size[1]), 1.0)
    area_frame = largura_px * altura_px

    motivos_criticos: List[str] = []
    avisos: List[str] = []
    erro_reproj_max_m = float("inf")
    area_px = 0.0
    proporcao_px = 0.0
    proporcao_real = 0.0

    if src_pts.shape != (4, 2) or not np.isfinite(src_pts).all():
        motivos_criticos.append("pontos_nao_finitos_ou_formato_invalido")
        return {
            "valido": False,
            "suspeito": True,
            "motivos": motivos_criticos,
            "area_px2": 0.0,
            "area_frac_frame": 0.0,
            "erro_reprojecao_max_m": erro_reproj_max_m,
            "proporcao_px": 0.0,
            "proporcao_real": 0.0,
        }

    # 1. Arestas cruzadas / ordem não convexa
    arestas_cruzadas = _segmentos_se_cruzam(src_pts[0], src_pts[1], src_pts[2], src_pts[3]) or _segmentos_se_cruzam(
        src_pts[1], src_pts[2], src_pts[3], src_pts[0]
    )
    if arestas_cruzadas:
        motivos_criticos.append("arestas_cruzadas")

    hull = cv2.convexHull(src_pts)
    area_original = float(cv2.contourArea(src_pts))
    area_hull = float(cv2.contourArea(hull))
    area_px = area_original

    if len(hull) < 4:
        motivos_criticos.append("pontos_colineares_ou_concavos")
    elif area_hull > 1e-6 and area_original < 0.90 * area_hull:
        motivos_criticos.append("quadrilatero_nao_convexo_ou_cruzado")

    # 2. Área mínima absoluta e relativa ao frame
    area_frac = area_hull / area_frame
    if area_hull < max(area_minima_px2, 0.01 * area_frame):
        motivos_criticos.append(f"area_muito_pequena({area_frac * 100.0:.2f}%_frame)")
    elif area_frac < 0.05:
        avisos.append(f"area_reduzida({area_frac * 100.0:.2f}%_frame)")

    # 3. Colinearidade de tripletos consecutivos (ângulo degenerado)
    for i in range(4):
        p0 = src_pts[i]
        p1 = src_pts[(i + 1) % 4]
        p2 = src_pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 < 5.0 or n2 < 5.0:
            motivos_criticos.append("aresta_degenerada")
            break
        seno = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / (n1 * n2)
        if seno < 0.08:  # ~4.6 graus
            motivos_criticos.append("pontos_quase_colineares")
            break

    # 4. Proporção geométrica básica (imagem vs medidas reais)
    largura_sup = float(np.hypot(*(src_pts[1] - src_pts[0])))
    largura_inf = float(np.hypot(*(src_pts[2] - src_pts[3])))
    altura_esq = float(np.hypot(*(src_pts[3] - src_pts[0])))
    altura_dir = float(np.hypot(*(src_pts[2] - src_pts[1])))
    largura_media_px = 0.5 * (largura_sup + largura_inf)
    altura_media_px = 0.5 * (altura_esq + altura_dir)

    if altura_media_px < 0.04 * altura_px:
        avisos.append("altura_aparente_muito_baixa")

    largura_real = max(float(np.hypot(*(dst_pts[1] - dst_pts[0]))), 1e-3)
    altura_real = max(float(np.hypot(*(dst_pts[3] - dst_pts[0]))), 1e-3)
    proporcao_real = largura_real / altura_real
    proporcao_px = largura_media_px / max(altura_media_px, 1.0)

    razao_distorcao = max(proporcao_px / max(proporcao_real, 1e-3), proporcao_real / max(proporcao_px, 1e-3))
    if razao_distorcao > 6.0:
        avisos.append(f"proporcao_suspeita(px={proporcao_px:.2f},real={proporcao_real:.2f})")

    # 5. Estabilidade da matriz H e erro básico de reprojeção
    if not motivos_criticos:
        matriz_h = cv2.getPerspectiveTransform(src_pts, dst_pts)
        det_h = abs(float(np.linalg.det(matriz_h))) if np.isfinite(matriz_h).all() else 0.0
        if not np.isfinite(matriz_h).all() or det_h < 1e-12:
            motivos_criticos.append("matriz_homografia_singular")
        else:
            projetados = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), matriz_h).reshape(-1, 2)
            erros = np.hypot(projetados[:, 0] - dst_pts[:, 0], projetados[:, 1] - dst_pts[:, 1])
            erro_reproj_max_m = float(np.max(erros)) if len(erros) > 0 and np.isfinite(erros).all() else float("inf")
            if not np.isfinite(erro_reproj_max_m) or erro_reproj_max_m > 0.50:
                motivos_criticos.append(f"erro_reprojecao_alto({erro_reproj_max_m:.3f}m)")
            elif erro_reproj_max_m > 0.15:
                avisos.append(f"erro_reprojecao_moderado({erro_reproj_max_m:.3f}m)")

    todos_motivos = motivos_criticos + avisos
    return {
        "valido": len(motivos_criticos) == 0,
        "suspeito": len(todos_motivos) > 0,
        "motivos": todos_motivos,
        "area_px2": round(area_px, 1),
        "area_frac_frame": round(area_frac, 4),
        "erro_reprojecao_max_m": round(erro_reproj_max_m, 4) if np.isfinite(erro_reproj_max_m) else None,
        "proporcao_px": round(proporcao_px, 3),
        "proporcao_real": round(proporcao_real, 3),
    }


def calcular_homografia(
    pontos_pixel: Optional[Sequence[Sequence[float]]],
    preset_medida: str = "grande_area",
    dimensoes_custom: Optional[Sequence[float]] = None,
    frame_size: Tuple[int, int] = (1920, 1080),
    info_out: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Calcula a matriz de homografia 3x3 (pixels -> metros reais) via cv2.getPerspectiveTransform.

    Args:
        pontos_pixel: Sequência com 4 coordenadas [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
            em pixels (ordem esperada: P1 sup-esq, P2 sup-dir, P3 inf-dir, P4 inf-esq).
            Caso seja None ou não contenha 4 pontos válidos, aplica fallback automático.
        preset_medida: Chave em PRESETS_MEDIDAS_CAMPO ('grande_area', 'meio_campo', 'personalizado').
        dimensoes_custom: Tupla (largura_m, altura_m) obrigatória quando preset_medida='personalizado'.
        frame_size: Dimensões (largura_px, altura_px) do vídeo para escalar o fallback automático.
        info_out: Dicionário opcional preenchido com metadados da validação geométrica.

    Returns:
        Matriz numpy (3, 3) float64 que projeta pontos da imagem para coordenadas métricas (X, Y).
    """
    largura_m, altura_m = _resolver_dimensoes_reais(preset_medida, dimensoes_custom)
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [largura_m, 0.0],
            [largura_m, altura_m],
            [0.0, altura_m],
        ],
        dtype=np.float32,
    )

    src_pts: Optional[np.ndarray] = None
    usou_fallback = False
    validacao: Optional[Dict[str, Any]] = None

    if pontos_pixel is not None and len(pontos_pixel) == 4:
        try:
            candidatos = np.asarray(pontos_pixel, dtype=np.float32).reshape(4, 2)
            # Reordena caso o quadrilátero tenha sido clicado fora de sequência horária
            if _quadrilatero_valido(candidatos):
                area_original = float(cv2.contourArea(candidatos))
                area_hull = float(cv2.contourArea(cv2.convexHull(candidatos)))
                if area_original < 0.90 * area_hull:
                    candidatos = _ordenar_quatro_pontos_horario(candidatos)

            validacao = validar_geometria_homografia(candidatos, dst_pts, frame_size=frame_size)
            if validacao["valido"]:
                src_pts = candidatos
                if validacao["suspeito"]:
                    logger.warning(
                        "[ALERTA_HOMOGRAFIA] preset=%s origem=manual motivos=%s "
                        "area_frame=%.2f%% reproj_max=%s proporcao_px=%.2f proporcao_real=%.2f",
                        preset_medida,
                        ",".join(validacao["motivos"]),
                        validacao["area_frac_frame"] * 100.0,
                        validacao["erro_reprojecao_max_m"],
                        validacao["proporcao_px"],
                        validacao["proporcao_real"],
                    )
            else:
                usou_fallback = True
                logger.warning(
                    "[ALERTA_HOMOGRAFIA] preset=%s origem=manual_rejeitada fallback=auto motivos=%s "
                    "area_frame=%.2f%%",
                    preset_medida,
                    ",".join(validacao["motivos"]),
                    validacao["area_frac_frame"] * 100.0,
                )
        except (TypeError, ValueError):
            usou_fallback = True
            logger.warning(
                "[ALERTA_HOMOGRAFIA] preset=%s origem=formato_invalido fallback=auto",
                preset_medida,
            )
    else:
        usou_fallback = True
        logger.info(
            "Menos de 4 pontos enviados (recebido=%s); ativando calibração fallback automática.",
            0 if pontos_pixel is None else len(pontos_pixel),
        )

    if src_pts is None:
        src_pts = _pontos_fallback_canonicos(frame_size=frame_size)
        validacao_fb = validar_geometria_homografia(src_pts, dst_pts, frame_size=frame_size)
        if validacao is None:
            validacao = validacao_fb

    matriz_homografia = cv2.getPerspectiveTransform(src_pts, dst_pts)
    if not np.isfinite(matriz_homografia).all() or abs(float(np.linalg.det(matriz_homografia))) < 1e-12:
        usou_fallback = True
        logger.warning(
            "[ALERTA_HOMOGRAFIA] preset=%s motivo=matriz_instavel fallback=auto",
            preset_medida,
        )
        src_fallback = _pontos_fallback_canonicos(frame_size=frame_size)
        matriz_homografia = cv2.getPerspectiveTransform(src_fallback, dst_pts)

    if info_out is not None:
        info_out.clear()
        info_out.update(
            {
                **(validacao or {}),
                "usou_fallback": usou_fallback,
                "preset_medida": preset_medida,
            }
        )

    return matriz_homografia.astype(np.float64)


def converter_pixel_para_metros(
    ponto_pixel: Sequence[float],
    matriz_homografia: np.ndarray,
) -> Tuple[float, float]:
    """Converte um ponto (x_px, y_px) da base dos pés para coordenadas (X, Y) em metros."""
    pts = np.array([[[float(ponto_pixel[0]), float(ponto_pixel[1])]]], dtype=np.float32)
    projetado = cv2.perspectiveTransform(pts, matriz_homografia.astype(np.float64))
    return float(projetado[0, 0, 0]), float(projetado[0, 0, 1])


def _projetar_lote_para_metros(
    pontos_px: np.ndarray,
    matriz_homografia: np.ndarray,
) -> np.ndarray:
    """Projeta um array (N, 2) de coordenadas em pixel para (N, 2) em metros."""
    if len(pontos_px) == 0:
        return np.empty((0, 2), dtype=np.float64)
    entrada = pontos_px.astype(np.float32).reshape(-1, 1, 2)
    saida = cv2.perspectiveTransform(entrada, matriz_homografia.astype(np.float64))
    return saida.reshape(-1, 2).astype(np.float64)


class _CompensadorPanoramicoOpticalFlow:
    """Compensa o movimento panorâmico de câmera (ex: Veo Cam) usando Sparse Optical Flow.

    Estima a transformação afim rígida/parcial apenas em pontos estáticos de fundo
    (mascarando as bounding boxes dos atletas), acumulando a matriz que traz cada frame
    atual de volta ao sistema de coordenadas do frame 0 calibrado.
    """

    def __init__(self, largura_px: int, altura_px: int) -> None:
        self.largura_px = largura_px
        self.altura_px = altura_px
        # Reduz resolução interna do Optical Flow (máx. 640px) para economizar CPU/RAM em servidores gratuitos
        self.escala_flow = min(1.0, 640.0 / float(max(largura_px, 1)))
        self.flow_w = max(1, int(round(largura_px * self.escala_flow)))
        self.flow_h = max(1, int(round(altura_px * self.escala_flow)))
        self.inv_escala = 1.0 / self.escala_flow
        self.diag_px = float(np.hypot(self.flow_w, self.flow_h))
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None
        # Matriz acumulada que mapeia pixels do frame atual t -> frame de referência 0
        self.c_t_para_ref: np.ndarray = np.eye(3, dtype=np.float64)
        self._frames_desde_redeteccao: int = 0
        # Acumuladores leves de CMC (apenas escalares, sem buffers extras de imagem)
        self.frames_atualizados: int = 0
        self.frames_pan_relevante: int = 0
        self.frames_pan_nao_compensado: int = 0
        self.deslocamento_acumulado_px: float = 0.0
        self.deslocamento_pan_max_frame_px: float = 0.0
        self.escala_acumulada: float = 1.0
        self.escala_acumulada_min: float = 1.0
        self.escala_acumulada_max: float = 1.0
        self.ultimo_pan_relevante: bool = False
        self.ultimo_pan_nao_compensado: bool = False
        self.ultimo_desloc_frame_frac: float = 0.0

        self._lk_params: Dict[str, Any] = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }

    def _criar_mascara_fundo(self, bboxes: Optional[np.ndarray]) -> np.ndarray:
        """Cria máscara binária ignorando atletas em movimento e bordas extremas (placar/HUD)."""
        mascara = np.full((self.flow_h, self.flow_w), 255, dtype=np.uint8)
        margem_y = int(0.05 * self.flow_h)
        mascara[:margem_y, :] = 0

        if bboxes is not None and len(bboxes) > 0:
            pad = max(4, int(round(12 * self.escala_flow)))
            for box in bboxes:
                x1 = max(0, int(box[0] * self.escala_flow) - pad)
                y1 = max(0, int(box[1] * self.escala_flow) - pad)
                x2 = min(self.flow_w, int(box[2] * self.escala_flow) + pad)
                y2 = min(self.flow_h, int(box[3] * self.escala_flow) + pad)
                mascara[y1:y2, x1:x2] = 0
        return mascara

    def _detectar_keypoints(self, gray: np.ndarray, bboxes: Optional[np.ndarray]) -> Optional[np.ndarray]:
        mascara = self._criar_mascara_fundo(bboxes)
        return cv2.goodFeaturesToTrack(
            gray,
            mask=mascara,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=max(10, int(round(20 * self.escala_flow))),
            blockSize=7,
        )

    def atualizar(self, frame_bgr: np.ndarray, bboxes_prev: Optional[np.ndarray] = None) -> np.ndarray:
        """Atualiza a estimativa de câmera para o frame atual e retorna C_{0 <- t} (3x3)."""
        self.ultimo_pan_relevante = False
        self.ultimo_pan_nao_compensado = False
        self.ultimo_desloc_frame_frac = 0.0

        if self.escala_flow < 1.0:
            frame_flow = cv2.resize(
                frame_bgr, (self.flow_w, self.flow_h), interpolation=cv2.INTER_AREA
            )
            curr_gray = cv2.cvtColor(frame_flow, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.prev_pts = self._detectar_keypoints(curr_gray, bboxes_prev)
            return self.c_t_para_ref

        if self.prev_pts is None or len(self.prev_pts) < 40 or self._frames_desde_redeteccao >= 15:
            self.prev_pts = self._detectar_keypoints(self.prev_gray, bboxes_prev)
            self._frames_desde_redeteccao = 0

        self.frames_atualizados += 1
        comp_ok = False
        desloc_frame_px = 0.0

        if self.prev_pts is not None and len(self.prev_pts) >= 12:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, curr_gray, self.prev_pts, None, **self._lk_params
            )
            if curr_pts is not None and status is not None:
                validos = status.reshape(-1) == 1
                pts_ant = self.prev_pts[validos].reshape(-1, 2)
                pts_atu = curr_pts[validos].reshape(-1, 2)

                if len(pts_ant) >= 12:
                    deslocamento_mediano = float(np.median(np.linalg.norm(pts_atu - pts_ant, axis=1)))
                    desloc_frame_px = deslocamento_mediano * self.inv_escala
                    desloc_frac = desloc_frame_px / float(max(self.largura_px, 1))
                    self.ultimo_desloc_frame_frac = desloc_frac
                    if desloc_frac >= PAN_FRAME_LIMIAR_FRAC_LARGURA:
                        self.ultimo_pan_relevante = True

                    # Só aplica transformação quando há movimento real acima do ruído subpixel
                    if deslocamento_mediano >= 0.25 * self.escala_flow:
                        affine, inliers = cv2.estimateAffinePartial2D(
                            pts_ant,
                            pts_atu,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=3.0,
                            maxIters=500,
                            confidence=0.99,
                        )
                        if affine is not None and inliers is not None and int(inliers.sum()) >= 10:
                            a, b, tx = float(affine[0, 0]), float(affine[0, 1]), float(affine[0, 2])
                            ty = float(affine[1, 2])
                            escala = float(np.hypot(a, b))
                            rot_deg = float(np.degrees(np.arctan2(b, a)))
                            translacao = float(np.hypot(tx, ty))

                            # Trava de estabilidade contra outliers em gramados homogêneos
                            if (
                                0.97 <= escala <= 1.03
                                and abs(rot_deg) <= 3.5
                                and translacao <= 0.15 * self.diag_px
                            ):
                                m_prev_para_curr = np.eye(3, dtype=np.float64)
                                m_prev_para_curr[0, 0] = a
                                m_prev_para_curr[0, 1] = b
                                m_prev_para_curr[0, 2] = tx * self.inv_escala
                                m_prev_para_curr[1, 0] = float(affine[1, 0])
                                m_prev_para_curr[1, 1] = float(affine[1, 1])
                                m_prev_para_curr[1, 2] = ty * self.inv_escala
                                if abs(float(np.linalg.det(m_prev_para_curr))) > 1e-6:
                                    m_curr_para_prev = np.linalg.inv(m_prev_para_curr)
                                    self.c_t_para_ref = self.c_t_para_ref @ m_curr_para_prev
                                    self.prev_pts = pts_atu.reshape(-1, 1, 2)
                                    comp_ok = True
                                    translacao_orig = translacao * self.inv_escala
                                    self.deslocamento_acumulado_px += translacao_orig
                                    if translacao_orig > self.deslocamento_pan_max_frame_px:
                                        self.deslocamento_pan_max_frame_px = translacao_orig
                                    self.ultimo_desloc_frame_frac = max(
                                        self.ultimo_desloc_frame_frac,
                                        translacao_orig / float(max(self.largura_px, 1)),
                                    )
                                    if self.ultimo_desloc_frame_frac >= PAN_FRAME_LIMIAR_FRAC_LARGURA:
                                        self.ultimo_pan_relevante = True
                                    self.escala_acumulada = float(
                                        np.clip(self.escala_acumulada * escala, 0.5, 2.0)
                                    )
                                    self.escala_acumulada_min = min(
                                        self.escala_acumulada_min, self.escala_acumulada
                                    )
                                    self.escala_acumulada_max = max(
                                        self.escala_acumulada_max, self.escala_acumulada
                                    )

        if self.ultimo_pan_relevante:
            self.frames_pan_relevante += 1
            if not comp_ok:
                self.deslocamento_acumulado_px += desloc_frame_px
                if desloc_frame_px > self.deslocamento_pan_max_frame_px:
                    self.deslocamento_pan_max_frame_px = desloc_frame_px
                self.ultimo_pan_nao_compensado = True
                self.frames_pan_nao_compensado += 1

        self.prev_gray = curr_gray
        self._frames_desde_redeteccao += 1
        return self.c_t_para_ref

    def resumo_cmc(self) -> Dict[str, Any]:
        """Retorna métricas resumidas de panning e deriva de escala para auditoria de confiança."""
        largura = float(max(self.largura_px, 1))
        desloc_acum_frac = self.deslocamento_acumulado_px / largura
        desloc_max_frac = self.deslocamento_pan_max_frame_px / largura
        frac_frames_pan = (
            self.frames_pan_relevante / float(self.frames_atualizados)
            if self.frames_atualizados > 0
            else 0.0
        )
        var_escala_pct = (self.escala_acumulada_max - self.escala_acumulada_min) * 100.0
        panning_detectado = (
            desloc_acum_frac >= PAN_ACUM_LIMIAR_INDICATIVO
            or frac_frames_pan >= 0.15
            or desloc_max_frac >= 0.03
        )
        escala_degradada = (
            var_escala_pct >= ESCALA_VARIACAO_LIMIAR_PCT
            or desloc_acum_frac >= PAN_ACUM_LIMIAR_DEGRADADO
        )
        if escala_degradada:
            confianca = "baixa"
        elif panning_detectado:
            confianca = "indicativa"
        else:
            confianca = "alta"

        return {
            "panning_detectado": panning_detectado,
            "escala_degradada": escala_degradada,
            "confianca_geometrica": confianca,
            "desloc_acum_frac_largura": round(desloc_acum_frac, 4),
            "desloc_max_frame_frac": round(desloc_max_frac, 4),
            "frac_frames_pan": round(frac_frames_pan, 4),
            "frames_pan_relevante": self.frames_pan_relevante,
            "frames_pan_nao_compensado": self.frames_pan_nao_compensado,
            "frames_atualizados": self.frames_atualizados,
            "variacao_escala_pct": round(var_escala_pct, 2),
        }


def _filtrar_saltos_impossiveis_df(
    df: pd.DataFrame,
    tracker_id: Optional[int] = None,
    limiar_ms: float = LIMIAR_SALTO_MAX_MS,
) -> Tuple[pd.DataFrame, int, float]:
    """Descarta observações com salto fisicamente impossível (|Δpos|/dt > limiar_ms)."""
    if len(df) < 2:
        return df, 0, 0.0

    ts = df["timestamp_seg"].to_numpy(dtype=np.float64)
    xs = df["x_raw"].to_numpy(dtype=np.float64)
    ys = df["y_raw"].to_numpy(dtype=np.float64)

    indices_validos: List[int] = [0]
    descartados = 0
    max_vel_descartada_ms = 0.0

    prev_idx = 0
    for i in range(1, len(df)):
        dt = ts[i] - ts[prev_idx]
        if dt <= 1e-4:
            descartados += 1
            continue
        dist = float(np.hypot(xs[i] - xs[prev_idx], ys[i] - ys[prev_idx]))
        vel_ms = dist / dt
        if not np.isfinite(vel_ms) or vel_ms > limiar_ms:
            descartados += 1
            if np.isfinite(vel_ms) and vel_ms > max_vel_descartada_ms:
                max_vel_descartada_ms = vel_ms
            continue
        indices_validos.append(i)
        prev_idx = i

    if descartados > 0:
        logger.warning(
            "[OUTLIER] tracker_id=%s descartados=%d/%d max_salto=%.1f km/h (limiar=%.1f km/h)",
            tracker_id if tracker_id is not None else "?",
            descartados,
            len(df),
            max_vel_descartada_ms * 3.6,
            limiar_ms * 3.6,
        )

    return df.iloc[indices_validos].reset_index(drop=True), descartados, max_vel_descartada_ms


def _suavizar_serie_e_velocidades(
    observacoes: List[Tuple[float, float, float, Tuple[float, float, float, float]]],
    fps: float,
    tracker_id: Optional[int] = None,
    _stats: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Rejeita saltos impossíveis, suaviza (X, Y) em metros com dt real e deriva velocidade sustentada."""
    if not observacoes:
        return {
            "serie_temporal": [],
            "velocidades_ms": [],
            "velocidades_kmh": [],
        }

    df = pd.DataFrame(
        {
            "timestamp_seg": [obs[0] for obs in observacoes],
            "x_raw": [obs[1] for obs in observacoes],
            "y_raw": [obs[2] for obs in observacoes],
            "bbox": [obs[3] for obs in observacoes],
        }
    ).sort_values("timestamp_seg", kind="mergesort")

    # Remove eventuais timestamps duplicados mantendo a primeira ocorrência
    df = df.drop_duplicates(subset=["timestamp_seg"], keep="first").reset_index(drop=True)
    n_brutos = len(df)

    # Rejeita saltos espúrios de homografia/tracking (> 12.0 m/s = 43.2 km/h) antes de suavizar
    df, descartados, _ = _filtrar_saltos_impossiveis_df(
        df, tracker_id=tracker_id, limiar_ms=LIMIAR_SALTO_MAX_MS
    )
    if _stats is not None:
        _stats["outliers_salto"] = _stats.get("outliers_salto", 0) + descartados

    if n_brutos >= MIN_AMOSTRAS_CHECK_OUTLIER_RATIO and (descartados / float(n_brutos)) > MAX_RAZAO_OUTLIERS_TRACK:
        logger.warning(
            "[TRACK_DESCARTADO] tracker_id=%s motivo=espurio outliers=%d/%d (%.0f%%)",
            tracker_id if tracker_id is not None else "?",
            descartados,
            n_brutos,
            (descartados / float(n_brutos)) * 100.0,
        )
        if _stats is not None:
            _stats["tracks_instaveis"] = _stats.get("tracks_instaveis", 0) + 1
        return {
            "serie_temporal": [],
            "velocidades_ms": [],
            "velocidades_kmh": [],
        }

    if len(df) < 2:
        return {
            "serie_temporal": [],
            "velocidades_ms": [],
            "velocidades_kmh": [],
        }

    # Calcula dt real entre frames (respeitando FRAME_STRIDE e eventuais lacunas de detecção)
    dt_raw = np.diff(df["timestamp_seg"].to_numpy(dtype=np.float64))
    dt_validos = dt_raw[dt_raw > 1e-4]
    dt_mediano = float(np.median(dt_validos)) if len(dt_validos) > 0 else (1.0 / max(fps, 1.0))
    fps_real = float(np.clip(1.0 / max(dt_mediano, 1e-3), 1.0, 120.0))

    # Pré-filtro mínimo apenas para fragmentos ultracurtos; decisão final fica em kinematics_engine.py
    duracao_track = float(df["timestamp_seg"].iloc[-1] - df["timestamp_seg"].iloc[0])
    if len(df) < MIN_AMOSTRAS_TRACK or duracao_track < MIN_DURACAO_TRACK_SEG:
        if _stats is not None:
            _stats["tracks_curtos"] = _stats.get("tracks_curtos", 0) + 1
        return {
            "serie_temporal": [],
            "velocidades_ms": [],
            "velocidades_kmh": [],
        }

    # Suavização espacial/temporal curta: EMA leve + média móvel centrada (~0.30–0.35s)
    ema_span = max(2, min(6, int(round(fps_real * 0.25))))
    janela_pos = max(3, int(round(fps_real * 0.35)) | 1)
    janela_vel = max(3, int(round(fps_real * JANELA_VEL_SUSTENTADA_SEG)) | 1)

    x_ema = df["x_raw"].ewm(span=ema_span, adjust=False).mean()
    y_ema = df["y_raw"].ewm(span=ema_span, adjust=False).mean()
    df["x_metros"] = x_ema.rolling(window=janela_pos, center=True, min_periods=1).mean()
    df["y_metros"] = y_ema.rolling(window=janela_pos, center=True, min_periods=1).mean()

    t_arr = df["timestamp_seg"].to_numpy(dtype=np.float64)
    x_arr = df["x_metros"].to_numpy(dtype=np.float64)
    y_arr = df["y_metros"].to_numpy(dtype=np.float64)

    vel_bruta_ms = np.zeros(len(df), dtype=np.float64)
    if len(df) >= 2:
        dt_arr = np.diff(t_arr)
        dist_arr = np.hypot(np.diff(x_arr), np.diff(y_arr))
        vel_passos = np.full(len(dt_arr), np.nan, dtype=np.float64)
        valido_dt = dt_arr > 1e-4
        vel_passos[valido_dt] = dist_arr[valido_dt] / dt_arr[valido_dt]

        # Se ainda restar passo acima do limite físico após suavização, descarta (NaN) e registra log
        outliers_pos = np.isfinite(vel_passos) & (vel_passos > LIMIAR_SALTO_MAX_MS)
        if np.any(outliers_pos):
            qtd_pos = int(np.sum(outliers_pos))
            if _stats is not None:
                _stats["outliers_vel"] = _stats.get("outliers_vel", 0) + qtd_pos
            logger.warning(
                "[OUTLIER_VEL] tracker_id=%s passos_pos_suave=%d max=%.1f km/h descartados (limiar=%.1f km/h)",
                tracker_id if tracker_id is not None else "?",
                qtd_pos,
                float(np.max(vel_passos[outliers_pos])) * 3.6,
                LIMIAR_SALTO_MAX_KMH,
            )
            vel_passos[outliers_pos] = np.nan

        vel_serie = pd.Series(np.concatenate([[vel_passos[0]], vel_passos]), dtype=np.float64)
        vel_serie = vel_serie.interpolate(method="linear", limit_direction="both").fillna(0.0)
        vel_bruta_ms = np.maximum(0.0, vel_serie.to_numpy(dtype=np.float64))

    vel_suave_ms = (
        pd.Series(vel_bruta_ms, dtype=np.float64)
        .rolling(window=janela_vel, center=True, min_periods=1)
        .mean()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    vel_suave_ms = np.maximum(0.0, vel_suave_ms)
    vel_suave_kmh = vel_suave_ms * 3.6

    serie_temporal: List[Tuple[float, float, float, Tuple[float, float, float, float]]] = []
    for row in df.itertuples(index=False):
        b = row.bbox
        bbox_arred = (
            round(float(b[0]), 2),
            round(float(b[1]), 2),
            round(float(b[2]), 2),
            round(float(b[3]), 2),
        )
        serie_temporal.append(
            (
                round(float(row.timestamp_seg), 4),
                round(float(row.x_metros), 3),
                round(float(row.y_metros), 3),
                bbox_arred,
            )
        )

    return {
        "serie_temporal": serie_temporal,
        "velocidades_ms": [round(float(v), 3) for v in vel_suave_ms],
        "velocidades_kmh": [round(float(v), 2) for v in vel_suave_kmh],
    }


_MODELO_CACHE: Dict[str, Any] = {}
_ONNX_CACHE: Dict[str, "_DetectorYoloOnnx"] = {}
_MODELS_DIR_DEFAULT = Path(__file__).resolve().parent.parent / "models"


def _baixar_arquivo_streaming(url: str, destino: Path, chunk_bytes: int = 256 * 1024) -> Path:
    """Baixa o modelo ONNX em streaming para disco sem carregar o arquivo inteiro na RAM."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destino.with_suffix(f"{destino.suffix}.tmp")
    logger.info("Baixando modelo ONNX de %s para %s...", url, destino)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(chunk_bytes)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(destino)
        return destino
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolver_onnx_path(model_path: str) -> Optional[Path]:
    """Localiza o arquivo .onnx local (ou baixa via YOLO_ONNX_URL) sem carregar PyTorch."""
    env_onnx = (os.environ.get("ONNX_MODEL_PATH") or "").strip()
    if env_onnx:
        p = Path(env_onnx)
        if p.is_file():
            return p

    candidato = Path(model_path)
    if candidato.suffix.lower() == ".onnx" and candidato.is_file():
        return candidato

    irmao_onnx = candidato.with_suffix(".onnx")
    if irmao_onnx.is_file():
        return irmao_onnx

    padrao_local = _MODELS_DIR_DEFAULT / "yolo11n.onnx"
    if padrao_local.is_file():
        return padrao_local

    onnx_url = (os.environ.get("YOLO_ONNX_URL") or "").strip()
    if onnx_url:
        try:
            return _baixar_arquivo_streaming(onnx_url, padrao_local)
        except Exception as exc:
            logger.warning("Falha ao baixar YOLO_ONNX_URL (%s): %s", onnx_url, exc)

    return None


class _DetectorYoloOnnx:
    """Inferência YOLO11n via ONNX Runtime (CPU) com consumo mínimo de RAM e sem PyTorch."""

    def __init__(self, onnx_path: Path, fallback_imgsz: int = 480) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess_opts.enable_mem_pattern = False
        sess_opts.enable_cpu_mem_arena = False

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else fallback_imgsz
        self.in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else fallback_imgsz
        logger.info(
            "ONNX Runtime inicializado: %s (entrada %dx%d, sem PyTorch).",
            onnx_path.name,
            self.in_w,
            self.in_h,
        )

    def detectar_pessoas(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retorna (xyxy float32 [M,4], confs float32 [M]) da classe 0 ('person') no frame."""
        orig_h, orig_w = frame_bgr.shape[:2]
        ratio = min(float(self.in_w) / float(max(orig_w, 1)), float(self.in_h) / float(max(orig_h, 1)))
        new_w = max(1, int(round(orig_w * ratio)))
        new_h = max(1, int(round(orig_h * ratio)))
        left = int(round((self.in_w - new_w) * 0.5 - 0.1))
        top = int(round((self.in_h - new_h) * 0.5 - 0.1))

        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas[top : top + new_h, left : left + new_w] = resized
        del resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        del canvas
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32) * (1.0 / 255.0)
        del rgb

        outputs = self.session.run(None, {self.input_name: blob})
        del blob
        preds = outputs[0][0]
        del outputs

        if preds.ndim != 2 or preds.size == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        # YOLO11: colunas [cx, cy, w, h, score_classe_0 ('person'), ...]
        scores = preds[:, 4]
        mask = scores >= conf_threshold
        if not np.any(mask):
            del preds
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        filt = preds[mask]
        confs = scores[mask].astype(np.float32)
        del preds

        cx, cy, bw, bh = filt[:, 0], filt[:, 1], filt[:, 2], filt[:, 3]
        del filt

        inv_ratio = 1.0 / ratio
        x1 = np.clip((cx - bw * 0.5 - left) * inv_ratio, 0.0, float(orig_w))
        y1 = np.clip((cy - bh * 0.5 - top) * inv_ratio, 0.0, float(orig_h))
        x2 = np.clip((cx + bw * 0.5 - left) * inv_ratio, 0.0, float(orig_w))
        y2 = np.clip((cy + bh * 0.5 - top) * inv_ratio, 0.0, float(orig_h))

        w_box = np.maximum(0.0, x2 - x1)
        h_box = np.maximum(0.0, y2 - y1)
        boxes_xywh = np.stack([x1, y1, w_box, h_box], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            confs.tolist(),
            float(conf_threshold),
            float(iou_threshold),
        )
        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

        idx = np.asarray(indices).reshape(-1)
        xyxy = np.stack([x1[idx], y1[idx], x2[idx], y2[idx]], axis=1).astype(np.float32)
        return xyxy, confs[idx]


def _obter_detector_onnx(onnx_path: Path, fallback_imgsz: int = 480) -> _DetectorYoloOnnx:
    """Reaproveita a sessão ONNX Runtime em memória para evitar recarga e picos de RAM."""
    chave = str(onnx_path.resolve())
    if chave not in _ONNX_CACHE:
        _ONNX_CACHE[chave] = _DetectorYoloOnnx(onnx_path, fallback_imgsz=fallback_imgsz)
    return _ONNX_CACHE[chave]


def _obter_modelo_yolo(model_path: str) -> Any:
    """Reaproveita o modelo Ultralytics em memória (fallback caso ONNX não esteja disponível)."""
    chave = str(model_path)
    if chave not in _MODELO_CACHE:
        try:
            import torch

            torch.set_num_threads(1)
        except Exception:
            pass
        from ultralytics import YOLO

        _MODELO_CACHE[chave] = YOLO(chave)
    return _MODELO_CACHE[chave]


def _criar_bytetrack(sv_mod: Any, fps: float) -> Any:
    """Instancia sv.ByteTrack com buffer estendido para evitar troca de IDs em oclusões."""
    fps_int = max(1, int(round(fps)))
    lost_buffer = max(30, int(round(fps_int * 1.5)))
    try:
        return sv_mod.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=lost_buffer,
            minimum_matching_threshold=0.80,
            frame_rate=fps_int,
        )
    except TypeError:
        try:
            return sv_mod.ByteTrack(frame_rate=fps_int)
        except TypeError:
            return sv_mod.ByteTrack()


def rastrear_atletas(
    video_path: Union[str, Path],
    matriz_homografia: Optional[np.ndarray],
    conf_threshold: float = 0.30,
    max_duracao_seg: float = MAX_DURACAO_VIDEO_SEG,
    model_path: str = "yolo11n.pt",
    frame_stride: Optional[int] = None,
    imgsz: Optional[int] = None,
    on_model_loaded: Optional[Callable[[str], None]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Detecta e rastreia atletas frame a frame usando YOLO11n (ONNX Runtime CPU ou Ultralytics) + ByteTrack.

    Args:
        video_path: Caminho do clipe de vídeo (máx. recomendado de 26 segundos).
        matriz_homografia: Matriz 3x3 gerada por calcular_homografia (se None, usa fallback).
        conf_threshold: Limiar mínimo de confiança do detector YOLO para classe 'person'.
        max_duracao_seg: Duração máxima processada em segundos (padrão: 26.0s).
        model_path: Caminho/nome do modelo (preferencialmente `.onnx`, fallback `yolo11n.pt`).
        frame_stride: Intervalo entre frames processados (None/0 = automático: 2 em >=24fps).
        imgsz: Dimensão de inferência (padrão: 640, configurável via YOLO_IMGSZ).
        on_model_loaded: Callback opcional invocado logo após carregar o detector (ex.: log de RAM).

    Returns:
        Dicionário mapeando cada `tracker_id` (int) para:
        {
            "tracker_id": int,
            "serie_temporal": [(timestamp_seg, x_metros, y_metros, bbox), ...],
            "velocidades_ms": [float, ...],
            "velocidades_kmh": [float, ...],
        }
    """
    try:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    import supervision as sv

    backend_pref = (os.environ.get("YOLO_BACKEND") or "auto").strip().lower()
    onnx_detector: Optional[_DetectorYoloOnnx] = None
    modelo: Any = None
    inference_ctx: Any = contextlib.nullcontext()
    backend_ativo = "ultralytics"

    caminho = Path(video_path)
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {caminho}")

    cap = cv2.VideoCapture(str(caminho))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {caminho}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 30.0

        # Stride configurável (FRAME_STRIDE): pula frames em clipes >= 24fps para cortar CPU/RAM pela metade
        if frame_stride is None:
            env_stride = int(os.environ.get("FRAME_STRIDE", "0") or "0")
            stride = env_stride if env_stride >= 1 else (2 if fps >= 24.0 else 1)
        else:
            stride = max(1, int(frame_stride))

        if imgsz is None:
            env_imgsz = int(os.environ.get("YOLO_IMGSZ", "480") or "480")
            yolo_imgsz = max(320, min(640, env_imgsz))
        else:
            yolo_imgsz = max(320, min(640, int(imgsz)))

        largura_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        altura_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

        # Reduz frame enviado ao detector (máx. 960px, configurável via MAX_DET_WIDTH)
        max_det_width = max(480, int(os.environ.get("MAX_DET_WIDTH", "960") or "960"))
        det_scale = min(1.0, float(max_det_width) / float(max(largura_px, 1)))
        det_w = max(1, int(round(largura_px * det_scale)))
        det_h = max(1, int(round(altura_px * det_scale)))
        inv_det_scale = 1.0 / det_scale

        if matriz_homografia is None:
            h_base = calcular_homografia(
                pontos_pixel=None,
                preset_medida="grande_area",
                frame_size=(largura_px, altura_px),
            )
        else:
            h_base = np.asarray(matriz_homografia, dtype=np.float64)
            if h_base.shape != (3, 3) or not np.isfinite(h_base).all():
                raise ValueError("matriz_homografia deve ser uma matriz numpy 3x3 finita.")

        fps_efetivo = fps / float(stride)

        # Seleciona ONNX Runtime CPU (sem importar torch/ultralytics) quando disponível
        if backend_pref in ("auto", "onnx"):
            onnx_path = _resolver_onnx_path(model_path)
            if onnx_path is not None:
                try:
                    onnx_detector = _obter_detector_onnx(onnx_path, fallback_imgsz=yolo_imgsz)
                    backend_ativo = f"onnx:{onnx_path.name}"
                except Exception as exc:
                    if backend_pref == "onnx":
                        raise RuntimeError(
                            f"Falha ao carregar modelo ONNX ({onnx_path}): {exc}"
                        ) from exc
                    logger.warning("Fallback para Ultralytics após erro no ONNX Runtime: %s", exc)
            elif backend_pref == "onnx":
                raise RuntimeError(
                    "YOLO_BACKEND=onnx definido, mas nenhum arquivo .onnx foi encontrado "
                    "(verifique ONNX_MODEL_PATH ou YOLO_ONNX_URL)."
                )

        if onnx_detector is None:
            try:
                import torch

                inference_ctx = torch.inference_mode()
            except Exception:
                inference_ctx = contextlib.nullcontext()
            modelo = _obter_modelo_yolo(model_path)
            backend_ativo = "ultralytics"

        if on_model_loaded is not None:
            on_model_loaded(backend_ativo)

        usar_sv_bytetrack = hasattr(sv, "ByteTrack")
        if onnx_detector is not None and not usar_sv_bytetrack:
            raise RuntimeError(
                f"supervision {getattr(sv, '__version__', '?')} não expõe sv.ByteTrack "
                "necessário para o backend ONNX. Fixe supervision>=0.25.0,<0.27.0."
            )
        tracker = _criar_bytetrack(sv, fps_efetivo) if usar_sv_bytetrack else None
        if not usar_sv_bytetrack:
            logger.warning(
                "supervision %s não expõe ByteTrack; usando tracking nativo ByteTrack do Ultralytics.",
                getattr(sv, "__version__", "desconhecida"),
            )
        compensador_camera = _CompensadorPanoramicoOpticalFlow(largura_px, altura_px)

        observacoes_por_atleta: Dict[int, List[Tuple[float, float, float, Tuple[float, float, float, float]]]] = {}
        meta_atleta: Dict[int, List[float]] = {}  # [total, n_borda, n_pan, h_min, h_max]
        bboxes_anteriores: Optional[np.ndarray] = None
        frame_idx = 0
        frames_processados = 0

        with inference_ctx:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                timestamp_seg = frame_idx / fps
                if timestamp_seg > max_duracao_seg:
                    del frame
                    break

                if stride > 1 and (frame_idx % stride) != 0:
                    del frame
                    frame_idx += 1
                    continue

                # Compensação de movimento panorâmico (C_{0 <- t})
                c_t_para_ref = compensador_camera.atualizar(frame, bboxes_prev=bboxes_anteriores)
                h_efetiva = h_base @ c_t_para_ref

                if det_scale < 1.0:
                    frame_det = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
                else:
                    frame_det = frame

                resultados: Any = None
                if onnx_detector is not None:
                    xyxy_det, confs_det = onnx_detector.detectar_pessoas(
                        frame_det,
                        conf_threshold=conf_threshold,
                    )
                    if len(xyxy_det) > 0:
                        deteccoes = sv.Detections(
                            xyxy=xyxy_det,
                            confidence=confs_det,
                            class_id=np.zeros(len(xyxy_det), dtype=int),
                        )
                    else:
                        deteccoes = sv.Detections.empty()
                    del xyxy_det, confs_det
                    deteccoes_rastreadas = tracker.update_with_detections(deteccoes)
                    del deteccoes
                elif usar_sv_bytetrack and tracker is not None:
                    resultados = modelo.predict(
                        frame_det,
                        classes=[0],
                        conf=conf_threshold,
                        imgsz=yolo_imgsz,
                        verbose=False,
                    )
                    deteccoes = sv.Detections.from_ultralytics(resultados[0])
                    deteccoes_rastreadas = tracker.update_with_detections(deteccoes)
                    del deteccoes
                else:
                    resultados = modelo.track(
                        frame_det,
                        classes=[0],
                        conf=conf_threshold,
                        imgsz=yolo_imgsz,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )
                    deteccoes_rastreadas = sv.Detections.from_ultralytics(resultados[0])

                if len(deteccoes_rastreadas) > 0 and deteccoes_rastreadas.tracker_id is not None:
                    xyxy = (
                        (deteccoes_rastreadas.xyxy * inv_det_scale).astype(np.float32, copy=False)
                        if det_scale < 1.0
                        else deteccoes_rastreadas.xyxy
                    )
                    tracker_ids = deteccoes_rastreadas.tracker_id
                    bboxes_anteriores = xyxy.copy()

                    # Base dos pés de cada atleta: ponto médio horizontal em X e base inferior Y2
                    pontos_pes_px = np.column_stack(
                        [
                            (xyxy[:, 0] + xyxy[:, 2]) * 0.5,
                            xyxy[:, 3],
                        ]
                    )
                    # Em frame com panning forte sem compensação confiável, evita transformar fundo em sprint
                    if not compensador_camera.ultimo_pan_nao_compensado:
                        pontos_metros = _projetar_lote_para_metros(pontos_pes_px, h_efetiva)
                        pan_frame = compensador_camera.ultimo_pan_relevante
                        lim_x_min = 0.05 * largura_px
                        lim_x_max = 0.95 * largura_px
                        lim_y_min = 0.08 * altura_px
                        lim_y_max = 0.96 * altura_px

                        for i, tid_raw in enumerate(tracker_ids):
                            if tid_raw is None:
                                continue
                            tid = int(tid_raw)
                            x_m = float(pontos_metros[i, 0])
                            y_m = float(pontos_metros[i, 1])
                            if not (np.isfinite(x_m) and np.isfinite(y_m)):
                                continue

                            x1_b = float(xyxy[i, 0])
                            y1_b = float(xyxy[i, 1])
                            x2_b = float(xyxy[i, 2])
                            y2_b = float(xyxy[i, 3])
                            bbox = (x1_b, y1_b, x2_b, y2_b)
                            observacoes_por_atleta.setdefault(tid, []).append(
                                (timestamp_seg, x_m, y_m, bbox)
                            )

                            pe_x = 0.5 * (x1_b + x2_b)
                            pe_y = y2_b
                            em_borda = (
                                pe_x < lim_x_min
                                or pe_x > lim_x_max
                                or pe_y < lim_y_min
                                or pe_y > lim_y_max
                            )
                            alt_b = max(1.0, y2_b - y1_b)
                            st_tid = meta_atleta.get(tid)
                            if st_tid is None:
                                meta_atleta[tid] = [1.0, 1.0 if em_borda else 0.0, 1.0 if pan_frame else 0.0, alt_b, alt_b]
                            else:
                                st_tid[0] += 1.0
                                if em_borda:
                                    st_tid[1] += 1.0
                                if pan_frame:
                                    st_tid[2] += 1.0
                                if alt_b < st_tid[3]:
                                    st_tid[3] = alt_b
                                if alt_b > st_tid[4]:
                                    st_tid[4] = alt_b
                        del pontos_metros
                    del xyxy, pontos_pes_px
                else:
                    bboxes_anteriores = None

                # Libera referências frame a frame sem acumular imagens ou tensores em memória
                if frame_det is not frame:
                    del frame_det
                del frame, deteccoes_rastreadas
                if resultados is not None:
                    del resultados

                frames_processados += 1
                if frames_processados % 45 == 0:
                    gc.collect()

                frame_idx += 1

    finally:
        cap.release()
        gc.collect()

    # Resumo global de deslocamento de câmara (CMC leve)
    cmc = compensador_camera.resumo_cmc()
    if cmc["panning_detectado"] or cmc["escala_degradada"]:
        logger.warning(
            "[ALERTA_HOMOGRAFIA] motivo=panning_ou_escala_com_H_fixa confianca=%s "
            "desloc_acum=%.1f%%_largura desloc_max_frame=%.2f%% frames_pan=%d/%d "
            "frames_pan_nao_comp=%d var_escala=%.1f%%",
            cmc["confianca_geometrica"],
            cmc["desloc_acum_frac_largura"] * 100.0,
            cmc["desloc_max_frame_frac"] * 100.0,
            cmc["frames_pan_relevante"],
            cmc["frames_atualizados"],
            cmc["frames_pan_nao_compensado"],
            cmc["variacao_escala_pct"],
        )

    # Consolida séries temporais e velocidades instantâneas suavizadas
    stats_rastreamento: Dict[str, int] = {
        "tracks_curtos": 0,
        "tracks_instaveis": 0,
        "outliers_salto": 0,
        "outliers_vel": 0,
    }
    resultado_final: Dict[int, Dict[str, Any]] = {}
    for tid, obs in sorted(observacoes_por_atleta.items()):
        # Descarta ruídos isolados com pouquíssimas amostras antes da suavização
        if len(obs) < MIN_AMOSTRAS_TRACK:
            stats_rastreamento["tracks_curtos"] += 1
            continue
        dados_suavizados = _suavizar_serie_e_velocidades(
            obs,
            fps=fps_efetivo,
            tracker_id=tid,
            _stats=stats_rastreamento,
        )
        if len(dados_suavizados["serie_temporal"]) < 2:
            continue

        st_tid = meta_atleta.get(tid)
        if st_tid and st_tid[0] > 0:
            frac_borda = st_tid[1] / st_tid[0]
            frac_pan = st_tid[2] / st_tid[0]
            var_escala_bbox = st_tid[4] / max(st_tid[3], 1.0)
        else:
            frac_borda = 0.0
            frac_pan = 0.0
            var_escala_bbox = 1.0

        resultado_final[tid] = {
            "tracker_id": tid,
            **dados_suavizados,
            "qualidade_track": {
                "confianca_geometrica": cmc["confianca_geometrica"],
                "panning_detectado": bool(cmc["panning_detectado"]),
                "escala_degradada": bool(cmc["escala_degradada"]),
                "frac_borda": round(frac_borda, 3),
                "frac_pan": round(frac_pan, 3),
                "var_escala_bbox": round(var_escala_bbox, 3),
            },
        }

    logger.info(
        "[TRACK_RESUMO] backend=%s fps_orig=%.1f stride=%d fps_efetivo=%.1f "
        "tracks_brutos=%d tracks_validos=%d tracks_curtos_filtrados=%d "
        "tracks_instaveis_filtrados=%d outliers_salto=%d outliers_vel=%d "
        "panning=%s desloc_cam_pct=%.1f confianca_geo=%s frames_pan_nao_comp=%d",
        backend_ativo,
        fps,
        stride,
        fps_efetivo,
        len(observacoes_por_atleta),
        len(resultado_final),
        stats_rastreamento["tracks_curtos"],
        stats_rastreamento["tracks_instaveis"],
        stats_rastreamento["outliers_salto"],
        stats_rastreamento["outliers_vel"],
        cmc["panning_detectado"],
        cmc["desloc_acum_frac_largura"] * 100.0,
        cmc["confianca_geometrica"],
        cmc["frames_pan_nao_compensado"],
    )

    return resultado_final
