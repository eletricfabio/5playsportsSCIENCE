"""Módulo de renderização de vídeo anotado para o sistema 5playsports SCIENCE.

Passo 3 de 4:
Recebe o vídeo original (até 26s), a saída de rastreamento do `vision_tracker.py`,
nomes personalizados e IDs ocultos, e gera um `.mp4` leve e compatível com
navegadores web (`avc1` com fallback automático para `mp4v`) contendo:
1. Elipses nos pés dos atletas ativos (`sv.EllipseAnnotator`)
2. Rastros coloridos dos últimos 25 frames (`sv.TraceAnnotator`)
3. Etiquetas flutuantes com ID, primeiro nome e velocidade (`sv.LabelAnnotator`)
4. HUD superior discreto e semitransparente com resumo do clipe
"""

from __future__ import annotations

import gc
import inspect
import logging
import os
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger("5playsports.video_renderer")

MAX_DURACAO_VIDEO_SEG: float = 26.0
TRAVA_VELOCIDADE_MAX_KMH: float = 38.0

# Paleta de alto contraste sobre gramado (alinhada ao front-end 5playsports SCIENCE)
PALETA_ATLETAS_HEX: List[str] = [
    "#38BDF8",
    "#F2C811",
    "#4ADE80",
    "#FB923C",
    "#F472B6",
    "#A78BFA",
    "#2DD4BF",
    "#F87171",
    "#FBBF24",
    "#60A5FA",
]


def _texto_ascii_cv2(texto: str) -> str:
    """Remove diacríticos para evitar '?' no renderer bitmap padrão do OpenCV."""
    normalizado = unicodedata.normalize("NFKD", texto)
    return normalizado.encode("ascii", "ignore").decode("ascii")


def _formatar_etiqueta_atleta(
    tracker_id: int,
    nome_customizado: Optional[str],
    velocidade_kmh: float,
) -> str:
    """Formata etiqueta flutuante: '#02 Lucas - 18.2 km/h' ou '#01 - 24.5 km/h'."""
    prefixo = f"#{str(int(tracker_id)).zfill(2)}"
    nome_padrao = f"Atleta {prefixo}"
    nome_limpo = (nome_customizado or "").strip()

    if nome_limpo and nome_limpo.lower() != nome_padrao.lower():
        primeiro_nome = _texto_ascii_cv2(nome_limpo.split()[0])
        if primeiro_nome:
            return f"{prefixo} {primeiro_nome} - {velocidade_kmh:.1f} km/h"

    return f"{prefixo} - {velocidade_kmh:.1f} km/h"


def _calcular_resumo_hud(
    dados_rastreamento: Mapping[int, Mapping[str, Any]],
    ids_ocultos: Set[int],
    metricas_cinematicas: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[int, float, float]:
    """Calcula (atletas_rastreados, maior_velocidade_kmh, distancia_media_m) dos atletas ativos."""
    if metricas_cinematicas:
        ativos = [
            m
            for m in metricas_cinematicas
            if int(m.get("tracker_id", -1)) not in ids_ocultos
        ]
        if ativos:
            qtd = len(ativos)
            max_vel = max(float(m.get("Max_Speed_kmh", 0.0)) for m in ativos)
            dist_media = float(np.mean([float(m.get("Total_Dist_m", 0.0)) for m in ativos]))
            return qtd, min(max_vel, TRAVA_VELOCIDADE_MAX_KMH), dist_media

    velocidades_max: List[float] = []
    distancias_totais: List[float] = []

    for tid_raw, dados in dados_rastreamento.items():
        tid = int(tid_raw)
        if tid in ids_ocultos:
            continue

        serie = dados.get("serie_temporal", [])
        if len(serie) < 2:
            continue

        xs = np.array(
            [float(p["x_metros"] if isinstance(p, Mapping) else p[1]) for p in serie],
            dtype=np.float64,
        )
        ys = np.array(
            [float(p["y_metros"] if isinstance(p, Mapping) else p[2]) for p in serie],
            dtype=np.float64,
        )
        dist = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
        distancias_totais.append(dist)

        vels = dados.get("velocidades_kmh", [])
        vel_max_atleta = min(float(max(vels)) if vels else 0.0, TRAVA_VELOCIDADE_MAX_KMH)
        velocidades_max.append(vel_max_atleta)

    if not distancias_totais:
        return 0, 0.0, 0.0

    return (
        len(distancias_totais),
        float(max(velocidades_max)) if velocidades_max else 0.0,
        float(np.mean(distancias_totais)),
    )


def _indexar_deteccoes_por_frame(
    dados_rastreamento: Mapping[int, Mapping[str, Any]],
    ids_ocultos: Set[int],
    fps: float,
) -> Dict[int, List[Tuple[int, Tuple[float, float, float, float], float]]]:
    """Indexa observações (tracker_id, bbox, vel_kmh) por índice de frame do vídeo."""
    por_frame: Dict[int, List[Tuple[int, Tuple[float, float, float, float], float]]] = {}

    for tid_raw, dados in dados_rastreamento.items():
        tid = int(tid_raw)
        if tid in ids_ocultos:
            continue

        serie = dados.get("serie_temporal", [])
        vels_kmh = dados.get("velocidades_kmh", [])

        for idx, ponto in enumerate(serie):
            if isinstance(ponto, Mapping):
                ts = float(ponto["timestamp_seg"])
                bbox_raw = ponto["bbox"]
            else:
                ts = float(ponto[0])
                bbox_raw = ponto[3]

            frame_idx = max(0, int(round(ts * fps)))
            bbox = (
                float(bbox_raw[0]),
                float(bbox_raw[1]),
                float(bbox_raw[2]),
                float(bbox_raw[3]),
            )
            vel = float(vels_kmh[idx]) if idx < len(vels_kmh) else 0.0
            vel = float(np.clip(vel, 0.0, TRAVA_VELOCIDADE_MAX_KMH))

            por_frame.setdefault(frame_idx, []).append((tid, bbox, vel))

    return por_frame


def _desenhar_hud_superior(
    frame: np.ndarray,
    atletas_rastreados: int,
    maior_velocidade_kmh: float,
    distancia_media_m: float,
) -> np.ndarray:
    """Desenha barra semitransparente discreta no topo com o resumo físico do clipe."""
    altura, largura = frame.shape[:2]
    altura_barra = max(38, min(52, int(round(altura * 0.065))))

    overlay = frame.copy()
    # Fundo escuro executivo (#111827 -> BGR: 39, 24, 17)
    cv2.rectangle(overlay, (0, 0), (largura, altura_barra), (39, 24, 17), thickness=-1)
    frame_com_hud = cv2.addWeighted(overlay, 0.74, frame, 0.26, 0.0)

    # Filete dourado inferior (#F2C811 -> BGR: 17, 200, 242)
    cv2.line(frame_com_hud, (0, altura_barra), (largura, altura_barra), (17, 200, 242), thickness=2)

    escala_fonte = max(0.45, min(0.65, largura / 2200.0))
    espessura = 1 if largura < 1280 else 2
    y_texto = int(altura_barra * 0.66)

    titulo = "5playsports SCIENCE"
    resumo = (
        f"Atletas Rastreados: {atletas_rastreados}  |  "
        f"Maior Velocidade: {maior_velocidade_kmh:.1f} km/h  |  "
        f"Distancia Media: {distancia_media_m:.1f} m"
    )

    cv2.putText(
        frame_com_hud,
        titulo,
        (16, y_texto),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala_fonte,
        (17, 200, 242),
        espessura,
        cv2.LINE_AA,
    )

    (largura_resumo, _), _ = cv2.getTextSize(
        resumo, cv2.FONT_HERSHEY_SIMPLEX, escala_fonte, espessura
    )
    x_resumo = max(230, largura - largura_resumo - 16)
    cv2.putText(
        frame_com_hud,
        resumo,
        (x_resumo, y_texto),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala_fonte,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return frame_com_hud


def _abrir_video_writer(
    output_path: Path,
    fps: float,
    tamanho: Tuple[int, int],
) -> cv2.VideoWriter:
    """Inicializa cv2.VideoWriter temporário ('mp4v' ou 'avc1') antes da transcodificação FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    largura, altura = tamanho

    for codec in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (largura, altura))
        if writer.isOpened():
            logger.info("VideoWriter inicializado com codec '%s' em %s.", codec, output_path)
            return writer
        writer.release()

    raise RuntimeError(
        f"Não foi possível inicializar VideoWriter MP4 (codecs mp4v/avc1) em: {output_path}"
    )


def _converter_para_h264_web(temp_mp4: Path, destino_mp4: Path) -> None:
    """Converte o MP4 temporário do OpenCV para H.264 (yuv420p) compatível com Chrome/Safari/iOS/Android."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        logger.warning(
            "Binário 'ffmpeg' não encontrado no PATH; mantendo arquivo gerado pelo OpenCV."
        )
        temp_mp4.replace(destino_mp4)
        return

    comando = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(temp_mp4),
        "-vcodec",
        "libx264",
        "-preset",
        "ultrafast",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "28",
        "-movflags",
        "+faststart",
        str(destino_mp4),
    ]
    proc: Optional[subprocess.Popen[str]] = None
    try:
        proc = subprocess.Popen(
            comando,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        _, stderr = proc.communicate(timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Falha ao converter vídeo com FFmpeg (código {proc.returncode}): "
                f"{(stderr or '')[-400:]}"
            )
    except subprocess.TimeoutExpired as exc:
        if proc is not None:
            proc.kill()
            proc.wait(timeout=5)
        raise RuntimeError("Timeout na conversão FFmpeg H.264 (120s).") from exc
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stderr is not None:
                proc.stderr.close()
        gc.collect()


def _criar_anotadores_supervision() -> Tuple[Any, Any, Any]:
    """Instancia os anotadores Supervision configurados para o padrão visual do campo."""
    import supervision as sv

    paleta = sv.ColorPalette.from_hex(PALETA_ATLETAS_HEX)

    label_kwargs: Dict[str, Any] = {
        "color": paleta,
        "text_color": sv.Color.from_hex("#111827"),
        "text_scale": 0.45,
        "text_thickness": 1,
        "text_padding": 4,
    }
    try:
        label_params = inspect.signature(sv.LabelAnnotator.__init__).parameters
        if "text_position" in label_params:
            label_kwargs["text_position"] = sv.Position.TOP_CENTER
        if "color_lookup" in label_params:
            label_kwargs["color_lookup"] = sv.ColorLookup.TRACK
    except (TypeError, ValueError):
        pass

    try:
        ellipse_annotator = sv.EllipseAnnotator(
            color=paleta,
            thickness=2,
            color_lookup=sv.ColorLookup.TRACK,
        )
        trace_annotator = sv.TraceAnnotator(
            color=paleta,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=25,
            thickness=2,
            color_lookup=sv.ColorLookup.TRACK,
        )
    except TypeError:
        # Compatibilidade caso a versão instalada do supervision use assinatura simplificada
        ellipse_annotator = sv.EllipseAnnotator(color=paleta, thickness=2)
        trace_annotator = sv.TraceAnnotator(
            color=paleta,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=25,
            thickness=2,
        )

    label_annotator = sv.LabelAnnotator(**label_kwargs)
    return ellipse_annotator, trace_annotator, label_annotator


def renderizar_video_anotado(
    video_path: Union[str, Path],
    dados_rastreamento: Mapping[int, Mapping[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    nomes_customizados: Optional[Mapping[Union[int, str], str]] = None,
    ids_ocultos: Optional[Iterable[Union[int, str]]] = None,
    max_duracao_seg: float = MAX_DURACAO_VIDEO_SEG,
    metricas_cinematicas: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Path:
    """Renderiza clipe MP4 anotado com elipses, rastros (25 frames), etiquetas e HUD superior.

    Args:
        video_path: Caminho do vídeo original (processado até `max_duracao_seg`, padrão 26s).
        dados_rastreamento: Dicionário retornado por `vision_tracker.rastrear_atletas`.
        output_path: Caminho do `.mp4` de saída. Se `None`, salva ao lado de `outputs/` ou do vídeo.
        nomes_customizados: Mapa `{tracker_id: "Lucas Andrade"}` para renomear etiquetas.
        ids_ocultos: Lista/conjunto de `tracker_id` a ocultar totalmente no vídeo anotado.
        max_duracao_seg: Limite máximo de duração em segundos (padrão: 26.0s).
        metricas_cinematicas: Lista opcional do Passo 2 para exibir métricas exatas no HUD.

    Returns:
        `Path` do arquivo `.mp4` gerado.
    """
    import supervision as sv

    caminho_entrada = Path(video_path)
    if not caminho_entrada.is_file():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {caminho_entrada}")

    if output_path is None:
        destino = caminho_entrada.with_name(f"{caminho_entrada.stem}_anotado.mp4")
    else:
        destino = Path(output_path)

    ocultos_set: Set[int] = {int(tid) for tid in (ids_ocultos or [])}
    nomes_map: Dict[int, str] = {
        int(k): str(v) for k, v in (nomes_customizados or {}).items()
    }

    temp_mp4 = destino.with_name(f"{destino.stem}_cv2_tmp.mp4")

    try:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass

    cap = cv2.VideoCapture(str(caminho_entrada))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo original: {caminho_entrada}")

    writer: Optional[cv2.VideoWriter] = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 30.0

        largura_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        altura_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        # Redimensiona vídeos 1080p para reduzir consumo de RAM no OpenCV e FFmpeg (padrão: máx. 960px)
        max_render_width = max(480, int(os.environ.get("MAX_RENDER_WIDTH", "960") or "960"))
        escala = 1.0
        if largura_orig > max_render_width:
            escala = float(max_render_width) / float(largura_orig)
        largura_out = int(round(largura_orig * escala))
        altura_out = int(round(altura_orig * escala))
        # Garante dimensões pares exigidas pelo codec H.264 (yuv420p)
        largura_out -= largura_out % 2
        altura_out -= altura_out % 2
        escala_x = float(largura_out) / float(largura_orig)
        escala_y = float(altura_out) / float(altura_orig)

        writer = _abrir_video_writer(temp_mp4, fps=fps, tamanho=(largura_out, altura_out))
        ellipse_annotator, trace_annotator, label_annotator = _criar_anotadores_supervision()

        deteccoes_por_frame = _indexar_deteccoes_por_frame(
            dados_rastreamento=dados_rastreamento,
            ids_ocultos=ocultos_set,
            fps=fps,
        )
        atletas_hud, vel_max_hud, dist_media_hud = _calcular_resumo_hud(
            dados_rastreamento=dados_rastreamento,
            ids_ocultos=ocultos_set,
            metricas_cinematicas=metricas_cinematicas,
        )

        frame_idx = 0
        ultimos_itens: List[Tuple[int, Tuple[float, float, float, float], float]] = []
        ultimo_frame_com_det = -999
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_seg = frame_idx / fps
            if timestamp_seg > max_duracao_seg:
                del frame
                break

            if largura_out != largura_orig or altura_out != altura_orig:
                frame = cv2.resize(frame, (largura_out, altura_out), interpolation=cv2.INTER_AREA)

            itens_frame = deteccoes_por_frame.get(frame_idx)
            if itens_frame:
                ultimos_itens = itens_frame
                ultimo_frame_com_det = frame_idx
            elif ultimos_itens and (frame_idx - ultimo_frame_com_det) <= 3:
                # Mantém as elipses/etiquetas estáveis entre frames pulados pelo stride
                itens_frame = ultimos_itens
            else:
                itens_frame = []

            if itens_frame:
                bboxes = np.array(
                    [
                        [
                            b[0] * escala_x,
                            b[1] * escala_y,
                            b[2] * escala_x,
                            b[3] * escala_y,
                        ]
                        for _, b, _ in itens_frame
                    ],
                    dtype=np.float32,
                )
                tracker_ids = np.array([tid for tid, _, _ in itens_frame], dtype=int)
                class_ids = np.zeros(len(itens_frame), dtype=int)

                deteccoes = sv.Detections(
                    xyxy=bboxes,
                    tracker_id=tracker_ids,
                    class_id=class_ids,
                )
                etiquetas = [
                    _formatar_etiqueta_atleta(tid, nomes_map.get(tid), vel_kmh)
                    for tid, _, vel_kmh in itens_frame
                ]

                frame = trace_annotator.annotate(scene=frame, detections=deteccoes)
                frame = ellipse_annotator.annotate(scene=frame, detections=deteccoes)
                frame = label_annotator.annotate(
                    scene=frame,
                    detections=deteccoes,
                    labels=etiquetas,
                )

            frame = _desenhar_hud_superior(
                frame=frame,
                atletas_rastreados=atletas_hud,
                maior_velocidade_kmh=vel_max_hud,
                distancia_media_m=dist_media_hud,
            )

            writer.write(frame)
            del frame
            frame_idx += 1

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        gc.collect()

    try:
        _converter_para_h264_web(temp_mp4, destino)
    finally:
        temp_mp4.unlink(missing_ok=True)
        gc.collect()

    return destino
