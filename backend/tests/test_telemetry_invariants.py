"""Testes leves de regressão de invariantes de telemetria (stdlib / unittest).

Execução:
    python3 -m unittest backend/tests/test_telemetry_invariants.py -v
    # ou com pytest:
    pytest backend/tests/test_telemetry_invariants.py -v
"""

from __future__ import annotations

import ast
import csv
import io
import math
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BACKEND_DIR / "app"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

COLUNAS_ESPERADAS = [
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

CSV_EXEMPLO = """Atleta,Data,Evento,Duracao_Min,Total_Dist_m,Metros_Min,Max_Speed_kmh,HSR_Dist_m,Sprint_Count,Alta_Int_Pct,Acc_gt3_Count,Dec_lt3_Count,Player_Load_AU
Atleta #01,2026-12-29,Treino,0.42,52.4,124.8,24.6,8.2,0,15.6,1,1,9.4
Atleta #02,2026-12-29,Treino,0.40,38.0,95.0,18.4,0.0,0,0.0,0,0,5.2
Atleta #03,2026-12-29,Treino,0.18,41.2,228.9,28.1,16.5,1,40.0,2,1,10.8
"""

try:
    import numpy as np  # noqa: F401
    import pandas as pd  # noqa: F401
    from app.kinematics_engine import (
        COLUNAS_CSV,
        gerar_csv,
        processar_telemetria_atletas,
    )

    TEM_DEPS_NUMERICAS = True
except ImportError:
    TEM_DEPS_NUMERICAS = False


def _validar_invariantes_linhas(linhas: list[dict[str, object]], colunas: list[str]) -> None:
    if colunas != COLUNAS_ESPERADAS:
        raise AssertionError(f"Schema CSV divergente: {colunas} != {COLUNAS_ESPERADAS}")

    for idx, row in enumerate(linhas):
        atleta = str(row.get("Atleta", f"#{idx}"))
        total_dist = float(row["Total_Dist_m"])
        hsr_dist = float(row["HSR_Dist_m"])
        alta_int_pct = float(row["Alta_Int_Pct"])
        max_speed = float(row["Max_Speed_kmh"])

        if not all(math.isfinite(v) for v in (total_dist, hsr_dist, alta_int_pct, max_speed)):
            raise AssertionError(f"{atleta}: contém valores não finitos.")
        if total_dist < 0.0 or hsr_dist < 0.0:
            raise AssertionError(f"{atleta}: distâncias negativas.")
        if hsr_dist > total_dist + 1e-6:
            raise AssertionError(f"{atleta}: HSR_Dist_m ({hsr_dist}) > Total_Dist_m ({total_dist}).")
        if not (0.0 <= alta_int_pct <= 100.0):
            raise AssertionError(f"{atleta}: Alta_Int_Pct ({alta_int_pct}) fora de [0, 100].")
        if hsr_dist == 0.0 and alta_int_pct != 0.0:
            raise AssertionError(f"{atleta}: HSR_Dist_m=0 mas Alta_Int_Pct={alta_int_pct}.")
        if math.isclose(max_speed, 38.0, abs_tol=1e-6):
            raise AssertionError(f"{atleta}: Max_Speed_kmh cravada exatamente em 38.0 km/h (suspeita de clamp).")


def _extrair_constantes_codigo(caminho: Path) -> tuple[list[float], list[str]]:
    """Extrai constantes numéricas e identificadores executáveis ignorando comentários/docstrings."""
    arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
    numeros: list[float] = []
    nomes: list[str] = []
    for node in ast.walk(arvore):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            numeros.append(float(node.value))
        elif isinstance(node, ast.Name):
            nomes.append(node.id)
    return numeros, nomes


class TestTelemetryInvariants(unittest.TestCase):
    def test_schema_exato_13_colunas_no_codigo(self) -> None:
        caminho = APP_DIR / "kinematics_engine.py"
        arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
        encontradas = None
        for node in arvore.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "COLUNAS_CSV":
                encontradas = ast.literal_eval(node.value)
                break
            if isinstance(node, ast.Assign):
                for alvo in node.targets:
                    if isinstance(alvo, ast.Name) and alvo.id == "COLUNAS_CSV":
                        encontradas = ast.literal_eval(node.value)
                        break
        self.assertEqual(encontradas, COLUNAS_ESPERADAS)

    def test_ausencia_de_clamp_38_em_codigo(self) -> None:
        for nome_arquivo in ("kinematics_engine.py", "vision_tracker.py"):
            numeros, nomes = _extrair_constantes_codigo(APP_DIR / nome_arquivo)
            self.assertNotIn(
                38.0,
                numeros,
                f"Constante literal 38.0 encontrada em código executável de {nome_arquivo}.",
            )
            self.assertFalse(
                any("TRAVA_VELOCIDADE" in n for n in nomes),
                f"Identificador TRAVA_VELOCIDADE encontrado em {nome_arquivo}.",
            )

    def test_invariantes_csv_de_exemplo(self) -> None:
        reader = csv.DictReader(io.StringIO(CSV_EXEMPLO.strip()))
        colunas = list(reader.fieldnames or [])
        linhas = list(reader)
        self.assertGreater(len(linhas), 0)
        _validar_invariantes_linhas(linhas, colunas)

    def test_marcadores_de_log_estruturado_presentes(self) -> None:
        vt = (APP_DIR / "vision_tracker.py").read_text(encoding="utf-8")
        ke = (APP_DIR / "kinematics_engine.py").read_text(encoding="utf-8")
        mp = (APP_DIR / "main.py").read_text(encoding="utf-8")
        self.assertIn("[TRACK_RESUMO]", vt)
        self.assertIn("[ALERTA_HOMOGRAFIA]", vt)
        self.assertIn("[TELEMETRIA_RESUMO]", ke)
        self.assertIn("[ALERTA_CALIBRACAO]", ke)
        self.assertIn("OUTPUT_TTL_HOURS", mp)
        self.assertIn("Retry-After", mp)
        self.assertIn("peak_rss_mb", mp)

    @unittest.skipUnless(TEM_DEPS_NUMERICAS, "numpy/pandas não instalados neste ambiente")
    def test_kinematics_engine_invariantes_ao_vivo(self) -> None:
        fps = 12.5
        duracao = 25.0
        n = int(duracao * fps)
        ts = [i / fps for i in range(n)]

        # Atleta 1: corrida sustentada normal (~5.8 m/s -> ~20.9 km/h)
        serie_corrida = [(t, 5.8 * t, 0.0, (10.0, 10.0, 50.0, 110.0)) for t in ts]
        # Atleta 2: trote leve + salto espúrio isolado (> 12 m/s)
        serie_outlier = [
            (t, (2.0 * t + (25.0 if i == 50 else 0.0)), 1.0, (10.0, 10.0, 50.0, 110.0))
            for i, t in enumerate(ts)
        ]
        # Atleta 3: presença real mas esparsa (deve ser mascarado, não descartado)
        serie_esparsa = [(t, 1.8 * t, 2.0, (10.0, 10.0, 50.0, 110.0)) for t in ts[::6]]

        dados = {
            1: {"tracker_id": 1, "serie_temporal": serie_corrida},
            2: {"tracker_id": 2, "serie_temporal": serie_outlier},
            3: {"tracker_id": 3, "serie_temporal": serie_esparsa},
        }
        metricas = processar_telemetria_atletas(
            dados_rastreamento=dados,
            data_sessao="2026-12-29",
            evento="Regressao",
            duracao_clipe_seg=duracao,
        )
        self.assertEqual(COLUNAS_CSV, COLUNAS_ESPERADAS)
        self.assertGreaterEqual(len(metricas), 2)
        _validar_invariantes_linhas(metricas, COLUNAS_CSV)

        csv_texto = str(gerar_csv(metricas))
        reader = csv.DictReader(io.StringIO(csv_texto.strip()))
        _validar_invariantes_linhas(list(reader), list(reader.fieldnames or []))


if __name__ == "__main__":
    unittest.main()
