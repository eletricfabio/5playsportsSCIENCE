"""Pacote principal do back-end 5playsports SCIENCE."""

from .vision_tracker import (
    PRESETS_MEDIDAS_CAMPO,
    calcular_homografia,
    converter_pixel_para_metros,
    rastrear_atletas,
)

__all__ = [
    "PRESETS_MEDIDAS_CAMPO",
    "calcular_homografia",
    "converter_pixel_para_metros",
    "rastrear_atletas",
]
