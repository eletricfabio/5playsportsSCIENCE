/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Crosshair,
  Download,
  Loader2,
  RefreshCw,
  RotateCcw,
  Trash2,
  Upload,
  Video,
  Wand2,
} from 'lucide-react';
import {
  DEFAULT_FALLBACK_POINTS_800x450,
  PRESETS_MEDIDAS_CAMPO,
  Point2D,
  PresetMedidaKey,
  computeHomographyMatrix,
  projectPixelToMeters,
} from './utils/homography';

const DEFAULT_API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:7860').replace(
  /\/+$/,
  ''
);
const API_URL_STORAGE_KEY = '5playsports_api_url';

function normalizeApiUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  return trimmed || DEFAULT_API_BASE_URL;
}

function getInitialApiUrl(): string {
  if (import.meta.env.VITE_API_URL) {
    return normalizeApiUrl(import.meta.env.VITE_API_URL);
  }
  try {
    const saved = window.localStorage.getItem(API_URL_STORAGE_KEY);
    if (saved) return normalizeApiUrl(saved);
  } catch {
    // Ignore storage access errors
  }
  return DEFAULT_API_BASE_URL;
}

function formatNetworkError(err: unknown, apiBaseUrl: string, fallbackMessage: string): string {
  if (err instanceof DOMException && err.name === 'AbortError') {
    return `O servidor em ${apiBaseUrl} demorou demais para responder (timeout). Se estiver no Render gratuito, aguarde alguns segundos enquanto a instância acorda e tente novamente.`;
  }
  if (err instanceof TypeError) {
    const isHttpsPage =
      typeof window !== 'undefined' && window.location.protocol === 'https:';
    const isHttpLocalTarget = /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(apiBaseUrl);
    const isHttpTarget = /^http:\/\//i.test(apiBaseUrl);
    const isRenderTarget = /onrender\.com/i.test(apiBaseUrl);

    if (isHttpsPage && isHttpLocalTarget) {
      return `Não foi possível conectar ao back-end em ${apiBaseUrl}. Este preview está rodando em HTTPS na nuvem e não consegue acessar um servidor em localhost. Faça o deploy da pasta backend/ (ex.: Render ou Hugging Face Spaces) e informe a URL HTTPS abaixo.`;
    }
    if (isHttpsPage && isHttpTarget) {
      return `Não foi possível conectar a ${apiBaseUrl} porque a página está em HTTPS e bloqueia requisições HTTP (mixed content). Use uma URL HTTPS do back-end.`;
    }
    if (isRenderTarget) {
      return `Falha de conexão com o back-end no Render (${apiBaseUrl}). Isso normalmente ocorre quando o serviço está reiniciando/sem deploy ativo (HTTP 502), acordando do modo de hibernação ou atingiu o limite de memória (512 MB no plano gratuito) ao processar um vídeo 1080p. Aguarde alguns segundos, verifique os logs do Render e tente novamente.`;
    }
    return `Não foi possível conectar ao back-end FastAPI em ${apiBaseUrl}. Verifique se o servidor está ativo (Render, Hugging Face Spaces ou uvicorn local na porta 7860) e tente novamente.`;
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return fallbackMessage;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 20000
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timeoutId);
  }
}

interface ApiAthlete {
  id: number;
  tag_atual: string;
  visivel: boolean;
  Atleta: string;
  Data: string;
  Evento: string;
  Duracao_Min: number;
  Total_Dist_m: number;
  Metros_Min: number;
  Max_Speed_kmh: number;
  HSR_Dist_m: number;
  Sprint_Count: number;
  Alta_Int_Pct: number;
  Acc_gt3_Count: number;
  Dec_lt3_Count: number;
  Player_Load_AU: number;
}

interface AnalisarVideoResponse {
  sessao_id: string;
  video_anotado_url: string;
  atletas: ApiAthlete[];
}

const ATHLETE_COLORS = [
  '#38BDF8',
  '#F2C811',
  '#4ADE80',
  '#FB923C',
  '#F472B6',
  '#A78BFA',
  '#2DD4BF',
  '#F87171',
  '#FBBF24',
  '#60A5FA',
];

const RECOMMENDED_AREA_POINTS: Point2D[] = [
  [124, 134],
  [578, 128],
  [736, 360],
  [44, 376],
];

export default function App() {
  // Passo 1: Upload & Calibração
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [framePreviewUrl, setFramePreviewUrl] = useState<string | null>(null);
  const [videoDurationSec, setVideoDurationSec] = useState<number | null>(null);
  const [videoDims, setVideoDims] = useState<{ width: number; height: number; fpsLabel: string }>({
    width: 1920,
    height: 1080,
    fpsLabel: '1920×1080',
  });
  const [evento, setEvento] = useState('Treino Tático Sub-20');
  const [dataSessao, setDataSessao] = useState(() => new Date().toISOString().slice(0, 10));
  const [preset, setPreset] = useState<PresetMedidaKey>('grande_area');
  const [customLargura, setCustomLargura] = useState<number>(30.0);
  const [customAltura, setCustomAltura] = useState<number>(50.0);
  const [calibPoints, setCalibPoints] = useState<Point2D[]>(RECOMMENDED_AREA_POINTS);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [hoverPixel, setHoverPixel] = useState<Point2D | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isDragOverFile, setIsDragOverFile] = useState(false);

  // Integração com API FastAPI
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(() => getInitialApiUrl());
  const [apiUrlDraft, setApiUrlDraft] = useState<string>(() => getInitialApiUrl());
  const [showApiConfig, setShowApiConfig] = useState(false);
  const [isTestingApi, setIsTestingApi] = useState(false);
  const [apiHealthState, setApiHealthState] = useState<'idle' | 'ok' | 'error'>('idle');
  const [apiHealthMessage, setApiHealthMessage] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isUpdatingTags, setIsUpdatingTags] = useState(false);
  const [isDownloadingCsv, setIsDownloadingCsv] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [sessaoId, setSessaoId] = useState<string | null>(null);
  const [annotatedVideoPath, setAnnotatedVideoPath] = useState<string | null>(null);
  const [videoRevision, setVideoRevision] = useState<number>(0);
  const [athletes, setAthletes] = useState<ApiAthlete[]>([]);
  const [csvFeedback, setCsvFeedback] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const calibSvgRef = useRef<SVGSVGElement>(null);
  const passo2Ref = useRef<HTMLElement>(null);
  const renameTimersRef = useRef<Record<number, number>>({});

  // Ping silencioso em GET /health ao abrir a página para acordar servidor gratuito
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${apiBaseUrl}/health`, { signal: controller.signal })
      .then((res) => {
        if (res.ok) {
          setApiHealthState('ok');
          setApiHealthMessage(null);
        } else {
          setApiHealthState('error');
          setApiHealthMessage(
            `O servidor respondeu com HTTP ${res.status} em /health (deploy em andamento, instância reiniciando ou indisponível).`
          );
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setApiHealthState('error');
        setApiHealthMessage(
          formatNetworkError(err, apiBaseUrl, `Não foi possível verificar ${apiBaseUrl}/health.`)
        );
      });
    return () => {
      controller.abort();
      Object.values(renameTimersRef.current).forEach((t) => window.clearTimeout(t));
    };
  }, [apiBaseUrl]);

  const handleTestAndSaveApiUrl = async () => {
    const normalized = normalizeApiUrl(apiUrlDraft);
    setApiUrlDraft(normalized);
    setIsTestingApi(true);
    setApiHealthMessage(null);
    setApiError(null);

    try {
      const response = await fetchWithTimeout(`${normalized}/health`, {}, 25000);
      if (!response.ok) {
        throw new Error(
          `Servidor respondeu com HTTP ${response.status} em /health. Se estiver no Render, aguarde o deploy concluir ou a instância acordar e tente novamente.`
        );
      }
      setApiBaseUrl(normalized);
      try {
        window.localStorage.setItem(API_URL_STORAGE_KEY, normalized);
      } catch {
        // Ignore storage errors
      }
      setApiHealthState('ok');
      setApiHealthMessage(`Conectado ao back-end em ${normalized}.`);
    } catch (err) {
      setApiHealthState('error');
      setApiHealthMessage(
        formatNetworkError(err, normalized, `Falha ao verificar ${normalized}/health.`)
      );
    } finally {
      setIsTestingApi(false);
    }
  };

  const activeDimensions = useMemo(() => {
    if (preset === 'personalizado') {
      return {
        larguraM: Number.isFinite(customLargura) && customLargura > 0 ? customLargura : 30.0,
        alturaM: Number.isFinite(customAltura) && customAltura > 0 ? customAltura : 50.0,
      };
    }
    const cfg = PRESETS_MEDIDAS_CAMPO[preset];
    return { larguraM: cfg.larguraM, alturaM: cfg.alturaM };
  }, [preset, customLargura, customAltura]);

  const effectiveCalibPoints = useMemo(() => {
    return calibPoints.length === 4 ? calibPoints : DEFAULT_FALLBACK_POINTS_800x450;
  }, [calibPoints]);

  const isUsingFallback = calibPoints.length !== 4;

  const homographyMatrix = useMemo(() => {
    const dstPts: Point2D[] = [
      [0, 0],
      [activeDimensions.larguraM, 0],
      [activeDimensions.larguraM, activeDimensions.alturaM],
      [0, activeDimensions.alturaM],
    ];
    return computeHomographyMatrix(effectiveCalibPoints, dstPts);
  }, [effectiveCalibPoints, activeDimensions]);

  const hoverMeters = useMemo(() => {
    if (!hoverPixel) return null;
    return projectPixelToMeters(hoverPixel, homographyMatrix);
  }, [hoverPixel, homographyMatrix]);

  const loadSelectedVideoFile = (file: File) => {
    setUploadError(null);
    setApiError(null);
    setSelectedFile(file);

    const objectUrl = URL.createObjectURL(file);
    const videoEl = document.createElement('video');
    videoEl.preload = 'metadata';
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.src = objectUrl;

    videoEl.onloadeddata = () => {
      const duration = Number.isFinite(videoEl.duration) ? videoEl.duration : 0;
      const w = videoEl.videoWidth || 1920;
      const h = videoEl.videoHeight || 1080;
      setVideoDurationSec(duration);
      setVideoDims({ width: w, height: h, fpsLabel: `${w}×${h}` });

      if (duration > 30.5) {
        setUploadError(
          `Este vídeo tem ${duration.toFixed(1)}s. Envie um clipe de até 30s para análise.`
        );
      }
      videoEl.currentTime = Math.min(0.05, Math.max(0, duration / 2));
    };

    videoEl.onseeked = () => {
      const canvas = document.createElement('canvas');
      canvas.width = videoEl.videoWidth || 1280;
      canvas.height = videoEl.videoHeight || 720;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
        setFramePreviewUrl(canvas.toDataURL('image/jpeg', 0.9));
      }
      URL.revokeObjectURL(objectUrl);
    };

    videoEl.onerror = () => {
      setFramePreviewUrl(null);
      setUploadError('Não foi possível ler o primeiro frame do vídeo selecionado.');
      URL.revokeObjectURL(objectUrl);
    };
  };

  const handleVideoFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      loadSelectedVideoFile(file);
    }
  };

  const handleFileDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOverFile(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      loadSelectedVideoFile(file);
    }
  };

  const getSvgCoords = (clientX: number, clientY: number): Point2D | null => {
    if (!calibSvgRef.current) return null;
    const rect = calibSvgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = Math.max(0, Math.min(800, Math.round(((clientX - rect.left) / rect.width) * 800)));
    const y = Math.max(0, Math.min(450, Math.round(((clientY - rect.top) / rect.height) * 450)));
    return [x, y];
  };

  const handleCalibSvgPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (draggingIdx !== null || calibPoints.length >= 4) return;
    const pt = getSvgCoords(e.clientX, e.clientY);
    if (!pt) return;
    setCalibPoints((prev) => (prev.length < 4 ? [...prev, pt] : prev));
  };

  const handlePointPointerDown = (idx: number, e: React.PointerEvent<SVGGElement>) => {
    const isPlaced = calibPoints.length === 4 || idx < calibPoints.length;
    if (!isPlaced) return;
    e.stopPropagation();
    setDraggingIdx(idx);
    try {
      calibSvgRef.current?.setPointerCapture(e.pointerId);
    } catch {
      // Ignore environments without pointer capture support
    }
    const pt = getSvgCoords(e.clientX, e.clientY);
    if (pt) {
      setHoverPixel(pt);
    }
  };

  const handleCalibSvgPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const pt = getSvgCoords(e.clientX, e.clientY);
    if (!pt) return;
    setHoverPixel(pt);

    if (draggingIdx !== null) {
      setCalibPoints((prev) => prev.map((item, idx) => (idx === draggingIdx ? pt : item)));
    }
  };

  const handleCalibSvgPointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (draggingIdx !== null) {
      setDraggingIdx(null);
      try {
        if (calibSvgRef.current?.hasPointerCapture(e.pointerId)) {
          calibSvgRef.current.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore release errors
      }
    }
  };

  const handleAnalyzeVideo = async () => {
    if (!selectedFile) {
      setApiError('Selecione um arquivo de vídeo (.MP4 ou .MOV) antes de processar.');
      return;
    }
    if (videoDurationSec !== null && videoDurationSec > 30.5) {
      setApiError('O vídeo selecionado ultrapassa 30 segundos. Corte o clipe antes de enviar.');
      return;
    }

    setIsAnalyzing(true);
    setApiError(null);
    setCsvFeedback(null);

    try {
      // Verifica se o servidor está ativo (útil após hibernação ou reinício 502 no Render)
      let healthOk = false;
      let lastHealthError: unknown = null;
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          const healthRes = await fetchWithTimeout(`${apiBaseUrl}/health`, {}, 20000);
          if (healthRes.ok) {
            healthOk = true;
            setApiHealthState('ok');
            setApiHealthMessage(null);
            break;
          }
          lastHealthError = new Error(
            `O back-end em ${apiBaseUrl} retornou HTTP ${healthRes.status} (serviço reiniciando, hibernando ou sem deploy ativo). Aguarde alguns segundos e tente novamente.`
          );
        } catch (healthErr) {
          lastHealthError = healthErr;
        }
        if (attempt === 0) {
          await new Promise((resolve) => window.setTimeout(resolve, 2500));
        }
      }
      if (!healthOk) {
        setApiHealthState('error');
        setShowApiConfig(true);
        throw lastHealthError || new Error(`Não foi possível alcançar ${apiBaseUrl}/health.`);
      }

      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('evento', evento.trim() || 'Treino Tático Sub-20');
      formData.append('data', dataSessao);
      formData.append('preset_medida', preset);

      if (calibPoints.length === 4) {
        const scaleX = videoDims.width / 800;
        const scaleY = videoDims.height / 450;
        const pontosEscalados = calibPoints.map(([x, y]) => [
          Math.round(x * scaleX),
          Math.round(y * scaleY),
        ]);
        formData.append('pontos_pixel', JSON.stringify(pontosEscalados));
      }

      if (preset === 'personalizado') {
        formData.append(
          'dimensoes_custom',
          JSON.stringify([activeDimensions.larguraM, activeDimensions.alturaM])
        );
      }

      const response = await fetch(`${apiBaseUrl}/api/analisar-video`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorBody = await response.json().catch(() => null);
        throw new Error(
          errorBody?.detail || `Falha no processamento (HTTP ${response.status}).`
        );
      }

      const result: AnalisarVideoResponse = await response.json();
      setSessaoId(result.sessao_id);
      setAnnotatedVideoPath(result.video_anotado_url);
      setVideoRevision((rev) => rev + 1);
      setAthletes(result.atletas || []);
      setApiHealthState('ok');

      passo2Ref.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (err) {
      if (err instanceof TypeError || (err instanceof DOMException && err.name === 'AbortError')) {
        setApiHealthState('error');
        setShowApiConfig(true);
      }
      setApiError(
        formatNetworkError(
          err,
          apiBaseUrl,
          'Erro de comunicação ao enviar o vídeo para análise.'
        )
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const patchAthleteUpdate = async (
    updates: Array<{ id: number; tag_atual?: string; visivel?: boolean }>
  ) => {
    if (!sessaoId) return;
    setIsUpdatingTags(true);
    setApiError(null);

    try {
      const response = await fetch(`${apiBaseUrl}/api/sessao/${sessaoId}/atletas`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updates),
      });

      if (!response.ok) {
        const errorBody = await response.json().catch(() => null);
        throw new Error(
          errorBody?.detail || `Erro ao atualizar atletas (HTTP ${response.status}).`
        );
      }

      const result: AnalisarVideoResponse = await response.json();
      setAthletes(result.atletas || []);
      setAnnotatedVideoPath(result.video_anotado_url);
    } catch (err) {
      if (err instanceof TypeError) {
        setApiHealthState('error');
        setShowApiConfig(true);
      }
      setApiError(
        formatNetworkError(
          err,
          apiBaseUrl,
          'Não foi possível salvar a alteração na sessão.'
        )
      );
    } finally {
      setIsUpdatingTags(false);
    }
  };

  const handleRenameInput = (athleteId: number, novoNome: string) => {
    setAthletes((prev) =>
      prev.map((a) =>
        a.id === athleteId ? { ...a, tag_atual: novoNome, Atleta: novoNome } : a
      )
    );

    if (renameTimersRef.current[athleteId]) {
      window.clearTimeout(renameTimersRef.current[athleteId]);
    }
    renameTimersRef.current[athleteId] = window.setTimeout(() => {
      patchAthleteUpdate([{ id: athleteId, tag_atual: novoNome }]);
    }, 450);
  };

  const handleRenameCommit = (athleteId: number, novoNome: string) => {
    if (renameTimersRef.current[athleteId]) {
      window.clearTimeout(renameTimersRef.current[athleteId]);
      delete renameTimersRef.current[athleteId];
    }
    patchAthleteUpdate([{ id: athleteId, tag_atual: novoNome }]);
  };

  const handleToggleVisibility = (athlete: ApiAthlete) => {
    const nextVisivel = !athlete.visivel;
    setAthletes((prev) =>
      prev.map((a) => (a.id === athlete.id ? { ...a, visivel: nextVisivel } : a))
    );
    patchAthleteUpdate([{ id: athlete.id, visivel: nextVisivel }]);
  };

  const handleExportCsv = async () => {
    if (!sessaoId) {
      setApiError('Processe um vídeo no Passo 1 antes de exportar a planilha CSV.');
      return;
    }

    setIsDownloadingCsv(true);
    setApiError(null);
    try {
      const response = await fetch(`${apiBaseUrl}/api/sessao/${sessaoId}/exportar-csv`);
      if (!response.ok) {
        const errorBody = await response.json().catch(() => null);
        throw new Error(
          errorBody?.detail || `Erro ao exportar CSV (HTTP ${response.status}).`
        );
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `5playsports_science_${dataSessao}_${sessaoId}.csv`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);

      const visibleCount = athletes.filter((a) => a.visivel).length;
      setCsvFeedback(
        `Planilha CSV baixada com ${visibleCount} atleta(s) e 13 colunas de telemetria física.`
      );
    } catch (err) {
      if (err instanceof TypeError) {
        setApiHealthState('error');
        setShowApiConfig(true);
      }
      setApiError(
        formatNetworkError(err, apiBaseUrl, 'Falha ao baixar o arquivo CSV do servidor.')
      );
    } finally {
      setIsDownloadingCsv(false);
    }
  };

  const visibleAthletes = useMemo(() => athletes.filter((a) => a.visivel), [athletes]);
  const fullAnnotatedVideoUrl = annotatedVideoPath
    ? `${apiBaseUrl}${annotatedVideoPath}${videoRevision > 0 ? `?v=${videoRevision}` : ''}`
    : null;

  const pointLabels = [
    'P1 (0,0)',
    `P2 (${activeDimensions.larguraM},0)`,
    `P3 (${activeDimensions.larguraM},${activeDimensions.alturaM})`,
    `P4 (0,${activeDimensions.alturaM})`,
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F3F4F6] text-[#111827]">
      {/* Executive Dark Header — 3-Zone Top Bar Contract */}
      <header className="bg-[#111827] text-white border-b-4 border-[#F2C811] sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-6 py-3.5 flex items-center justify-between gap-8">
          <a
            href="#passo-1"
            className="font-[Archivo] text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0"
          >
            5playsports SCIENCE
          </a>

          <nav aria-label="Navegação principal" className="hidden md:flex items-center gap-6">
            <a
              href="#passo-1"
              className="text-sm font-bold text-[#F2C811] hover:opacity-90 whitespace-nowrap shrink-0"
            >
              Calibração
            </a>
            <a
              href="#passo-2"
              className="text-sm font-bold text-[#E1E2E4] hover:text-white whitespace-nowrap shrink-0"
            >
              Rastreamento
            </a>
            <a
              href="#passo-3"
              className="text-sm font-bold text-[#E1E2E4] hover:text-white whitespace-nowrap shrink-0"
            >
              Telemetria CSV
            </a>
          </nav>

          <button
            type="button"
            onClick={handleExportCsv}
            disabled={!sessaoId || visibleAthletes.length === 0 || isDownloadingCsv}
            className="px-4 py-2 rounded bg-[#F2C811] text-[#111827] text-sm font-bold hover:opacity-95 disabled:opacity-45 disabled:cursor-not-allowed transition-opacity whitespace-nowrap shrink-0 cursor-pointer"
          >
            {isDownloadingCsv ? 'Exportando...' : 'Exportar CSV'}
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 md:px-6 py-6 flex flex-col gap-6">
        {/* Hero Overview & 3-Step Pipeline */}
        <section
          aria-label="Visão geral do fluxo"
          className="bg-white border border-[#E1E2E4] rounded-md p-6 flex flex-col gap-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="max-w-3xl">
              <p className="text-xs font-bold text-[#5C5F60] mb-1">
                5playsports SCIENCE · Visão Computacional
              </p>
              <h1
                className="font-[Archivo] text-2xl font-bold text-[#111827] leading-tight"
                style={{ textWrap: 'balance' }}
              >
                Extração de Telemetria Física por Vídeo
              </h1>
              <p className="text-sm text-[#444749] mt-1.5">
                Envie um clipe curto de até 30s para calibrar o campo, rastrear todos os atletas
                automaticamente e exportar a planilha física.
              </p>
            </div>

            <div className="text-right font-mono text-xs text-[#15803D] font-semibold tabular-nums">
              Fluxo em 3 Passos · Calibração, Vídeo e CSV
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-4 border-t border-[#E1E2E4]">
            <a
              href="#passo-1"
              className="flex items-center gap-3 p-3 rounded bg-[#F0F1F3] border border-[#E1E2E4] hover:border-[#111827] transition-colors"
            >
              <span className="w-7 h-7 rounded-full bg-[#111827] text-[#F2C811] font-mono text-xs font-semibold flex items-center justify-center shrink-0">
                1
              </span>
              <div className="min-w-0">
                <div className="text-xs text-[#5C5F60] font-bold">Passo 1</div>
                <div className="text-sm font-bold text-[#111827] truncate">
                  Upload &amp; Calibração Rápida
                </div>
              </div>
            </a>

            <a
              href="#passo-2"
              className="flex items-center gap-3 p-3 rounded bg-[#F0F1F3] border border-[#E1E2E4] hover:border-[#111827] transition-colors"
            >
              <span className="w-7 h-7 rounded-full bg-[#111827] text-[#F2C811] font-mono text-xs font-semibold flex items-center justify-center shrink-0">
                2
              </span>
              <div className="min-w-0">
                <div className="text-xs text-[#5C5F60] font-bold">Passo 2</div>
                <div className="text-sm font-bold text-[#111827] truncate">
                  Vídeo Rastreado &amp; Tags
                </div>
              </div>
            </a>

            <a
              href="#passo-3"
              className="flex items-center gap-3 p-3 rounded bg-[#F0F1F3] border border-[#E1E2E4] hover:border-[#111827] transition-colors"
            >
              <span className="w-7 h-7 rounded-full bg-[#15803D] text-white font-mono text-xs font-semibold flex items-center justify-center shrink-0">
                3
              </span>
              <div className="min-w-0">
                <div className="text-xs text-[#5C5F60] font-bold">Passo 3</div>
                <div className="text-sm font-bold text-[#111827] truncate">
                  Tabela Extraída &amp; CSV
                </div>
              </div>
            </a>
          </div>
        </section>

        {apiError && (
          <div
            role="alert"
            className="bg-[#FFEDE3] border border-[#BF0715] text-[#4D2600] rounded-md px-4 py-3 flex flex-col gap-3 text-xs"
          >
            <div className="flex items-start justify-between gap-4 font-bold">
              <div className="flex items-start gap-2">
                <AlertCircle className="w-4 h-4 text-[#BF0715] shrink-0 mt-0.5" />
                <span>{apiError}</span>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <button
                  type="button"
                  onClick={() => setShowApiConfig((prev) => !prev)}
                  className="underline cursor-pointer"
                >
                  {showApiConfig ? 'Ocultar URL' : 'Configurar URL'}
                </button>
                <button
                  type="button"
                  onClick={() => setApiError(null)}
                  className="underline cursor-pointer"
                >
                  Fechar
                </button>
              </div>
            </div>
          </div>
        )}

        {(showApiConfig || apiHealthState === 'error') && (
          <div className="bg-white border border-[#E1E2E4] rounded-md px-4 py-3 flex flex-col gap-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-bold text-[#111827]">
                Endereço do Back-end FastAPI (Render, Hugging Face Spaces ou servidor local)
              </span>
              <span
                className={`font-mono font-semibold ${
                  apiHealthState === 'ok'
                    ? 'text-[#15803D]'
                    : apiHealthState === 'error'
                      ? 'text-[#BF0715]'
                      : 'text-[#5C5F60]'
                }`}
              >
                {apiHealthState === 'ok'
                  ? 'Conectado'
                  : apiHealthState === 'error'
                    ? 'Sem conexão'
                    : 'Verificando...'}
              </span>
            </div>

            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="url"
                value={apiUrlDraft}
                onChange={(e) => setApiUrlDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleTestAndSaveApiUrl();
                }}
                placeholder="https://seu-servico.onrender.com"
                aria-label="URL do back-end FastAPI"
                className="flex-1 bg-[#F0F1F3] border border-[#E1E2E4] rounded px-3 py-2 font-mono text-xs text-[#111827] focus:border-[#111827] focus:outline-none"
              />
              <button
                type="button"
                onClick={handleTestAndSaveApiUrl}
                disabled={isTestingApi}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded bg-[#111827] text-white text-xs font-bold hover:opacity-90 disabled:opacity-50 cursor-pointer whitespace-nowrap"
              >
                {isTestingApi ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>Testando...</span>
                  </>
                ) : (
                  <>
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>Testar e Salvar</span>
                  </>
                )}
              </button>
            </div>

            {apiHealthMessage && (
              <p
                className={`font-medium ${
                  apiHealthState === 'ok' ? 'text-[#15803D]' : 'text-[#4D2600]'
                }`}
              >
                {apiHealthMessage}
              </p>
            )}
          </div>
        )}

        {/* PASSO 1: UPLOAD E CALIBRAÇÃO RÁPIDA */}
        <section
          id="passo-1"
          aria-label="Passo 1: Upload e Calibração Rápida"
          className="bg-white border border-[#E1E2E4] rounded-md p-6 flex flex-col gap-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#E1E2E4]">
            <div className="flex items-center gap-3">
              <span className="px-2.5 py-1 rounded bg-[#111827] text-[#F2C811] font-mono text-xs font-semibold">
                PASSO 1
              </span>
              <h2 className="font-[Archivo] text-lg font-bold text-[#111827]">
                Upload e Calibração Rápida (Homografia)
              </h2>
            </div>

            <div className="flex items-center gap-2 text-xs font-bold">
              {calibPoints.length === 4 ? (
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-[#15803D] text-white">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>
                    4 Pontos Calibrados · Escala Real ({activeDimensions.larguraM}m ×{' '}
                    {activeDimensions.alturaM}m)
                  </span>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-[#FFF0C7] text-[#3B2F00] border border-[#D97706]">
                  <Crosshair className="w-4 h-4" />
                  <span>{calibPoints.length}/4 Pontos · Fallback Automático Ativo</span>
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Coluna Esquerda: Upload & Parâmetros */}
            <div className="lg:col-span-4 flex flex-col gap-4">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOverFile(true);
                }}
                onDragLeave={() => setIsDragOverFile(false)}
                onDrop={handleFileDrop}
                className={`border-2 border-dashed rounded-md p-5 flex flex-col items-center text-center gap-3 transition-colors ${
                  isDragOverFile
                    ? 'border-[#111827] bg-[#FFF0C7]/50'
                    : 'border-[#C5C6C8] bg-[#F0F1F3]'
                }`}
              >
                <div className="w-11 h-11 rounded-full bg-[#FFF0C7] text-[#3B2F00] flex items-center justify-center">
                  <Video className="w-5 h-5" />
                </div>
                <div>
                  <p className="text-sm font-bold text-[#111827]">Clipe de Vídeo (máx. 30s)</p>
                  <p className="text-xs text-[#444749] mt-1">
                    Arraste ou selecione um arquivo .MP4 ou .MOV da Veo Cam ou câmera tática.
                  </p>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/mp4,video/quicktime,video/*"
                  onChange={handleVideoFileChange}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded bg-[#111827] text-white text-xs font-bold hover:opacity-90 cursor-pointer whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>{selectedFile ? 'Trocar Vídeo' : 'Selecionar Vídeo'}</span>
                </button>
                {uploadError && <p className="text-xs text-[#BF0715] font-bold">{uploadError}</p>}
              </div>

              {/* Metadados e Campos da Sessão */}
              <div className="bg-[#F0F1F3] border border-[#E1E2E4] rounded-md p-4 flex flex-col gap-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-[#5C5F60]">Arquivo Selecionado</span>
                  <span className="font-mono font-semibold text-[#3B2F00] tabular-nums">
                    {videoDurationSec !== null ? `${videoDurationSec.toFixed(1)}s` : '--'}
                  </span>
                </div>
                <p className="font-mono text-xs text-[#111827] break-all">
                  {selectedFile ? selectedFile.name : 'Nenhum arquivo selecionado'}
                </p>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-2.5 border-t border-[#E1E2E4]">
                  <div className="flex flex-col gap-1">
                    <label htmlFor="inp-evento" className="text-xs font-bold text-[#5C5F60]">
                      Nome do Evento
                    </label>
                    <input
                      id="inp-evento"
                      type="text"
                      value={evento}
                      onChange={(e) => setEvento(e.target.value)}
                      className="w-full bg-white border border-[#E1E2E4] rounded px-2.5 py-1.5 text-xs text-[#111827] focus:border-[#111827] focus:outline-none"
                    />
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="inp-data-sessao" className="text-xs font-bold text-[#5C5F60]">
                      Data da Sessão
                    </label>
                    <input
                      id="inp-data-sessao"
                      type="date"
                      value={dataSessao}
                      onChange={(e) => setDataSessao(e.target.value)}
                      className="w-full bg-white border border-[#E1E2E4] rounded px-2.5 py-1.5 font-mono text-xs text-[#111827] focus:border-[#111827] focus:outline-none"
                    />
                  </div>
                </div>

                <div className="pt-2 border-t border-[#E1E2E4] text-xs text-[#444749] flex items-center justify-between">
                  <span>Resolução</span>
                  <strong className="font-mono text-[#111827] tabular-nums">
                    {selectedFile ? videoDims.fpsLabel : '--'}
                  </strong>
                </div>
              </div>

              {/* Controles de Calibração */}
              <div className="bg-[#FFF0C7] border border-[#F2C811] rounded-md p-4 flex flex-col gap-3">
                <p className="text-xs text-[#3B2F00]">
                  <strong>Arraste P1–P4 sobre as linhas do campo</strong> para calibrar em metros
                  reais, ou limpe os pontos para usar o fallback automático.
                </p>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setCalibPoints(RECOMMENDED_AREA_POINTS)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-[#111827] text-[#F2C811] text-xs font-bold hover:opacity-90 cursor-pointer whitespace-nowrap"
                  >
                    <Wand2 className="w-3.5 h-3.5" />
                    <span>Calibração Automática</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setCalibPoints([])}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded bg-white border border-[#E1E2E4] text-[#111827] text-xs font-bold hover:bg-[#F0F1F3] cursor-pointer whitespace-nowrap"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Limpar Pontos</span>
                  </button>
                </div>
              </div>

              {/* Botão Principal de Processamento Real */}
              <button
                type="button"
                onClick={handleAnalyzeVideo}
                disabled={!selectedFile || isAnalyzing || (videoDurationSec !== null && videoDurationSec > 30.5)}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded bg-[#15803D] text-white text-sm font-bold hover:bg-[#006D30] disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Processando Vídeo (YOLO11n + ByteTrack)...</span>
                  </>
                ) : (
                  <>
                    <Video className="w-4 h-4" />
                    <span>Processar Vídeo e Extrair Telemetria</span>
                  </>
                )}
              </button>
            </div>

            {/* Coluna Direita: Canvas/SVG Interativo de Calibração */}
            <div className="lg:col-span-8 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-xs font-bold text-[#5C5F60]">
                  Preview do Primeiro Frame (00:00) · Arraste P1–P4 com mouse ou toque
                </span>

                <div className="flex flex-wrap items-center gap-2">
                  <label htmlFor="select-calib-ref" className="text-xs font-bold text-[#444749]">
                    Preset de Campo:
                  </label>
                  <select
                    id="select-calib-ref"
                    value={preset}
                    onChange={(e) => setPreset(e.target.value as PresetMedidaKey)}
                    className="bg-[#F0F1F3] border border-[#E1E2E4] rounded px-2.5 py-1.5 text-xs font-bold text-[#111827] focus:border-[#111827] focus:outline-none"
                  >
                    <option value="grande_area">Grande Área (40,3m × 16,5m)</option>
                    <option value="meio_campo">Meio-Campo Oficial (52,5m × 68,0m)</option>
                    <option value="personalizado">Campo Reduzido / Personalizado</option>
                  </select>
                </div>
              </div>

              {preset === 'personalizado' && (
                <div className="bg-[#F0F1F3] border border-[#E1E2E4] rounded p-3 flex flex-wrap items-center gap-4">
                  <div className="flex items-center gap-2">
                    <label htmlFor="custom-w" className="text-xs font-bold text-[#444749]">
                      Largura (m):
                    </label>
                    <input
                      id="custom-w"
                      type="number"
                      min={1}
                      step={0.5}
                      value={customLargura}
                      onChange={(e) => setCustomLargura(Number(e.target.value))}
                      className="w-24 bg-white border border-[#E1E2E4] rounded px-2 py-1 font-mono text-xs tabular-nums"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <label htmlFor="custom-h" className="text-xs font-bold text-[#444749]">
                      Altura (m):
                    </label>
                    <input
                      id="custom-h"
                      type="number"
                      min={1}
                      step={0.5}
                      value={customAltura}
                      onChange={(e) => setCustomAltura(Number(e.target.value))}
                      className="w-24 bg-white border border-[#E1E2E4] rounded px-2 py-1 font-mono text-xs tabular-nums"
                    />
                  </div>
                </div>
              )}

              <div className="relative w-full aspect-video rounded-md overflow-hidden border border-[#C5C6C8] bg-[#15803D] select-none">
                {framePreviewUrl ? (
                  <img
                    src={framePreviewUrl}
                    alt="Primeiro frame do vídeo enviado para calibração por homografia"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                ) : (
                  /* Guia visual do gramado antes do upload real */
                  <svg viewBox="0 0 800 450" className="w-full h-full">
                    <defs>
                      <linearGradient id="turfGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#14532D" />
                        <stop offset="100%" stopColor="#15803D" />
                      </linearGradient>
                    </defs>
                    <rect width="800" height="450" fill="url(#turfGrad)" />
                    <polygon
                      points="124,134 578,128 736,360 44,376"
                      fill="none"
                      stroke="rgba(255,255,255,0.45)"
                      strokeWidth="2"
                    />
                    <line
                      x1="351"
                      y1="131"
                      x2="390"
                      y2="368"
                      stroke="rgba(255,255,255,0.3)"
                      strokeWidth="1.5"
                    />
                    <text
                      x="400"
                      y="245"
                      textAnchor="middle"
                      fill="rgba(255,255,255,0.85)"
                      fontFamily="Archivo, sans-serif"
                      fontSize="16"
                      fontWeight="700"
                    >
                      Selecione um vídeo (.MP4 / .MOV) para exibir o 1º frame real
                    </text>
                  </svg>
                )}

                <svg
                  ref={calibSvgRef}
                  viewBox="0 0 800 450"
                  onPointerDown={handleCalibSvgPointerDown}
                  onPointerMove={handleCalibSvgPointerMove}
                  onPointerUp={handleCalibSvgPointerUp}
                  onPointerCancel={handleCalibSvgPointerUp}
                  onPointerLeave={() => {
                    if (draggingIdx === null) setHoverPixel(null);
                  }}
                  className="absolute inset-0 w-full h-full select-none touch-none cursor-crosshair"
                >
                  <polygon
                    points={effectiveCalibPoints.map((p) => p.join(',')).join(' ')}
                    fill={isUsingFallback ? 'rgba(217, 119, 6, 0.14)' : 'rgba(249, 115, 22, 0.16)'}
                    stroke={isUsingFallback ? '#D97706' : '#F97316'}
                    strokeWidth="2.5"
                    strokeDasharray="8 5"
                  />

                  {effectiveCalibPoints.map((pt, idx) => {
                    const isPlaced = !isUsingFallback || idx < calibPoints.length;
                    const isDragging = draggingIdx === idx;
                    const label = pointLabels[idx];
                    const boxW = Math.max(66, label.length * 6.8 + 14);
                    const boxX = Math.min(800 - boxW - 6, Math.max(6, pt[0] - boxW / 2));
                    const placeBelow = pt[1] < 42 && idx !== 3;
                    const boxY = placeBelow ? pt[1] + 15 : Math.max(6, pt[1] - 35);
                    const handleColor = isUsingFallback && !isPlaced ? '#D97706' : '#F97316';
                    const handleCursorClass = isDragging
                      ? 'cursor-crosshair'
                      : isPlaced
                        ? 'cursor-grab'
                        : 'cursor-crosshair';

                    return (
                      <g
                        key={idx}
                        onPointerDown={(e) => handlePointPointerDown(idx, e)}
                        className={handleCursorClass}
                      >
                        <circle cx={pt[0]} cy={pt[1]} r="20" fill="transparent" />
                        <circle
                          cx={pt[0]}
                          cy={pt[1]}
                          r="10"
                          fill={handleColor}
                          fillOpacity={isDragging ? 0.28 : 0.88}
                          stroke="#111827"
                          strokeWidth={isDragging ? '2.5' : '2'}
                        />
                        <line
                          x1={pt[0] - 6}
                          y1={pt[1]}
                          x2={pt[0] + 6}
                          y2={pt[1]}
                          stroke={isDragging ? '#FFFFFF' : '#111827'}
                          strokeWidth={isDragging ? '1.5' : '1.1'}
                          pointerEvents="none"
                        />
                        <line
                          x1={pt[0]}
                          y1={pt[1] - 6}
                          x2={pt[0]}
                          y2={pt[1] + 6}
                          stroke={isDragging ? '#FFFFFF' : '#111827'}
                          strokeWidth={isDragging ? '1.5' : '1.1'}
                          pointerEvents="none"
                        />
                        {isDragging && (
                          <circle
                            cx={pt[0]}
                            cy={pt[1]}
                            r="1.5"
                            fill="#F2C811"
                            pointerEvents="none"
                          />
                        )}
                        <rect
                          x={boxX}
                          y={boxY}
                          width={boxW}
                          height="21"
                          rx="4"
                          fill="#111827"
                          pointerEvents="none"
                        />
                        <text
                          x={boxX + boxW / 2}
                          y={boxY + 14}
                          textAnchor="middle"
                          fill="#F2C811"
                          fontFamily="Source Code Pro, monospace"
                          fontSize="10.5"
                          fontWeight="600"
                          pointerEvents="none"
                        >
                          {label}
                        </text>
                      </g>
                    );
                  })}
                </svg>

                {/* Live Pixel -> Meter Coordinate Probe */}
                <div className="pointer-events-none absolute bottom-3 left-3 px-3 py-1.5 rounded bg-[#111827]/90 text-white font-mono text-xs tabular-nums border border-[#C5C6C8]/40">
                  {hoverPixel && hoverMeters ? (
                    <span>
                      px=({hoverPixel[0]}, {hoverPixel[1]}) → campo=({hoverMeters[0].toFixed(2)}m,{' '}
                      {hoverMeters[1].toFixed(2)}m)
                    </span>
                  ) : (
                    <span>Arraste P1–P4 ou passe o cursor para testar a projeção (X, Y) em metros</span>
                  )}
                </div>
              </div>

              {/* Homography Matrix Output Strip */}
              <div className="bg-[#F0F1F3] border border-[#E1E2E4] rounded p-3 flex flex-wrap items-center justify-between gap-3 font-mono text-xs">
                <div className="text-[#444749]">
                  <span className="font-bold text-[#111827]">Matriz H (3×3):</span>{' '}
                  {isUsingFallback
                    ? 'Modo Fallback Trapezoidal Automático'
                    : 'Calibração Manual 4 Pontos'}
                </div>
                {homographyMatrix && (
                  <div className="text-[#111827] tabular-nums overflow-x-auto">
                    [{homographyMatrix[0].map((v) => v.toExponential(2)).join(', ')}] · [
                    {homographyMatrix[1].map((v) => v.toExponential(2)).join(', ')}]
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* PASSO 2: VÍDEO RASTREADO E TAGS */}
        <section
          id="passo-2"
          ref={passo2Ref}
          aria-label="Passo 2: Vídeo Rastreado e Tags"
          className="bg-white border border-[#E1E2E4] rounded-md p-6 flex flex-col gap-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#E1E2E4]">
            <div className="flex items-center gap-3">
              <span className="px-2.5 py-1 rounded bg-[#111827] text-[#F2C811] font-mono text-xs font-semibold">
                PASSO 2
              </span>
              <h2 className="font-[Archivo] text-lg font-bold text-[#111827]">
                Vídeo Rastreado e Tags (Visão Computacional)
              </h2>
            </div>

            <div className="flex items-center gap-3">
              {fullAnnotatedVideoUrl && (
                <button
                  type="button"
                  onClick={() => setVideoRevision((rev) => rev + 1)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#F0F1F3] border border-[#E1E2E4] text-xs font-bold text-[#111827] hover:bg-[#E1E2E4] cursor-pointer whitespace-nowrap"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Atualizar Vídeo</span>
                </button>
              )}
              <span className="text-xs font-bold text-[#15803D] font-mono tabular-nums">
                {visibleAthletes.length} Atleta(s) Ativo(s)
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-8 flex flex-col gap-3">
              <div className="relative w-full aspect-video rounded-md overflow-hidden border border-[#C5C6C8] bg-[#111827] flex items-center justify-center">
                {fullAnnotatedVideoUrl ? (
                  <video
                    key={fullAnnotatedVideoUrl}
                    src={fullAnnotatedVideoUrl}
                    controls
                    playsInline
                    preload="metadata"
                    className="w-full h-full object-contain bg-[#111827]"
                  />
                ) : (
                  <div className="px-6 text-center flex flex-col items-center gap-2 text-[#E1E2E4]">
                    <Video className="w-8 h-8 text-[#F2C811]" />
                    <p className="text-sm font-bold text-white">
                      Nenhum vídeo processado ainda
                    </p>
                    <p className="text-xs text-[#C5C6C8] max-w-md">
                      Selecione um clipe e clique em &ldquo;Processar Vídeo e Extrair Telemetria&rdquo; no
                      Passo 1 para assistir ao vídeo anotado em H.264.
                    </p>
                  </div>
                )}
              </div>
            </div>

            {/* Painel Lateral: Renomear Tags & Lixeira Real */}
            <aside
              aria-label="Painel de renomeação rápida de tags"
              className="lg:col-span-4 bg-[#F0F1F3] border border-[#E1E2E4] rounded-md p-4 flex flex-col gap-3"
            >
              <div className="flex items-center justify-between pb-2 border-b border-[#E1E2E4]">
                <div>
                  <h3 className="font-[Archivo] text-sm font-bold text-[#111827]">
                    Renomear Tags Detectadas
                  </h3>
                  <p className="text-xs text-[#444749]">
                    Edite nomes ou remova IDs (árbitro/comissão) em tempo real.
                  </p>
                </div>
                <span className="font-mono text-xs font-semibold text-[#111827] tabular-nums">
                  {isUpdatingTags ? 'Salvando...' : `${athletes.length} IDs`}
                </span>
              </div>

              {athletes.length === 0 ? (
                <p className="text-xs text-[#5C5F60] py-4 text-center">
                  Os atletas rastreados aparecerão aqui após o processamento do vídeo.
                </p>
              ) : (
                <div className="flex flex-col gap-2 max-h-[360px] overflow-y-auto pr-1">
                  {athletes.map((athlete, idx) => {
                    const color = ATHLETE_COLORS[idx % ATHLETE_COLORS.length];
                    const isHidden = !athlete.visivel;
                    return (
                      <div
                        key={athlete.id}
                        className={`bg-white border border-[#E1E2E4] rounded p-2 flex items-center gap-2 ${
                          isHidden ? 'opacity-55' : ''
                        }`}
                      >
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: color }}
                          aria-hidden="true"
                        />
                        <span className="font-mono text-xs text-[#444749] shrink-0">
                          #{String(athlete.id).padStart(2, '0')}
                        </span>
                        <input
                          type="text"
                          value={athlete.tag_atual}
                          disabled={isHidden}
                          aria-label={`Nome do atleta #${athlete.id}`}
                          onChange={(e) => handleRenameInput(athlete.id, e.target.value)}
                          onBlur={(e) => handleRenameCommit(athlete.id, e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              handleRenameCommit(athlete.id, e.currentTarget.value);
                            }
                          }}
                          className={`flex-1 min-w-0 bg-[#F0F1F3] border border-[#E1E2E4] rounded px-2 py-1 text-xs text-[#111827] focus:border-[#111827] focus:outline-none ${
                            isHidden ? 'line-through text-[#5C5F60]' : ''
                          }`}
                        />
                        <span className="font-mono text-xs font-semibold text-[#15803D] shrink-0 tabular-nums">
                          {athlete.Max_Speed_kmh.toFixed(1)} km/h
                        </span>
                        <button
                          type="button"
                          onClick={() => handleToggleVisibility(athlete)}
                          title={isHidden ? 'Restaurar atleta' : 'Remover da tabela'}
                          aria-label={isHidden ? 'Restaurar atleta' : 'Remover da tabela'}
                          className="p-1 rounded text-[#5C5F60] hover:text-[#BF0715] hover:bg-[#F0F1F3] cursor-pointer shrink-0"
                        >
                          {isHidden ? (
                            <RotateCcw className="w-3.5 h-3.5" />
                          ) : (
                            <Trash2 className="w-3.5 h-3.5" />
                          )}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </aside>
          </div>
        </section>

        {/* PASSO 3: TABELA EXTRAÍDA E EXPORTAÇÃO CSV */}
        <section
          id="passo-3"
          aria-label="Passo 3: Tabela Extraída e Exportação CSV"
          className="bg-white border border-[#E1E2E4] rounded-md p-6 flex flex-col gap-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-[#E1E2E4]">
            <div className="flex items-center gap-3">
              <span className="px-2.5 py-1 rounded bg-[#15803D] text-white font-mono text-xs font-semibold">
                PASSO 3
              </span>
              <div>
                <h2 className="font-[Archivo] text-lg font-bold text-[#111827]">
                  Tabela Extraída e Exportação CSV
                </h2>
                <p className="text-xs text-[#444749]">
                  Telemetria física consolidada de todos os atletas ativos no clipe.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={handleExportCsv}
              disabled={!sessaoId || visibleAthletes.length === 0 || isDownloadingCsv}
              className="inline-flex items-center gap-2 px-4 py-2 rounded bg-[#15803D] text-white text-sm font-bold hover:bg-[#006D30] disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap"
            >
              <Download className="w-4 h-4" />
              <span>{isDownloadingCsv ? 'Exportando...' : 'Exportar Planilha (.CSV)'}</span>
            </button>
          </div>

          {csvFeedback && (
            <div
              role="status"
              aria-live="polite"
              className="flex items-center justify-between gap-4 bg-[#15803D] text-white rounded px-4 py-2.5 text-xs font-bold"
            >
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>{csvFeedback}</span>
              </div>
              <button
                type="button"
                onClick={() => setCsvFeedback(null)}
                className="underline cursor-pointer"
              >
                Fechar
              </button>
            </div>
          )}

          <div className="overflow-x-auto border border-[#E1E2E4] rounded-md">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-[#F0F1F3] border-b border-[#E1E2E4] font-mono text-xs text-[#444749]">
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                    Atleta
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                    Data
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap">
                    Evento
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Duracao_Min
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Total_Dist_m
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Metros_Min
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Max_Speed_kmh
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    HSR_Dist_m
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Sprint_Count
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Alta_Int_Pct
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Acc_gt3_Count
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Dec_lt3_Count
                  </th>
                  <th scope="col" className="py-2.5 px-3 whitespace-nowrap text-right">
                    Player_Load_AU
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E1E2E4] text-xs">
                {visibleAthletes.length === 0 ? (
                  <tr>
                    <td colSpan={13} className="py-8 px-4 text-center text-[#5C5F60]">
                      Nenhuma telemetria extraída ainda. Envie um vídeo no Passo 1 para preencher a
                      tabela com as 13 métricas físicas.
                    </td>
                  </tr>
                ) : (
                  visibleAthletes.map((a) => (
                    <tr key={a.id} className="hover:bg-[#F0F1F3] transition-colors">
                      <td className="py-2.5 px-3 whitespace-nowrap font-bold text-[#111827]">
                        <span className="font-mono text-[#5C5F60] mr-1.5">
                          #{String(a.id).padStart(2, '0')}
                        </span>
                        {a.Atleta}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap font-mono text-[#444749] tabular-nums">
                        {a.Data}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-[#111827]">{a.Evento}</td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Duracao_Min.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono font-bold text-[#111827] tabular-nums">
                        {a.Total_Dist_m.toFixed(1)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Metros_Min.toFixed(1)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono font-bold text-[#15803D] tabular-nums">
                        {a.Max_Speed_kmh.toFixed(1)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.HSR_Dist_m.toFixed(1)}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Sprint_Count}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Alta_Int_Pct.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Acc_gt3_Count}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Dec_lt3_Count}
                      </td>
                      <td className="py-2.5 px-3 whitespace-nowrap text-right font-mono tabular-nums">
                        {a.Player_Load_AU.toFixed(1)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </div>
  );
}
