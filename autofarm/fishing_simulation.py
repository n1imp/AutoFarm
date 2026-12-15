import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from autofarm.fishing import Image, SignalName, write_png

WIDTH, HEIGHT = 640, 360
TILE_WIDTH, TILE_HEIGHT = 124, 24
LABELS: dict[SignalName, str] = {
    "idle": "PESCAR",
    "charging": "CARGA",
    "casting": "LANCAMENTO",
    "perfect": "PERFECT",
    "waiting": "AGUARDE",
    "bite": "FISGOU!",
    "reeling": "Clique Rapido",
    "reward": "RECOMPENSA",
    "recovery": "RECUPERANDO",
    "paused": "PAUSADO",
}
POSITIONS: dict[SignalName, tuple[int, int]] = {
    "idle": (20, 18),
    "charging": (104, 98),
    "casting": (392, 20),
    "perfect": (248, 52),
    "waiting": (40, 228),
    "bite": (200, 282),
    "reeling": (344, 172),
    "reward": (48, 22),
    "recovery": (212, 300),
    "paused": (390, 288),
}
SEQUENCE: tuple[tuple[SignalName, ...], ...] = (
    ("idle",),
    ("charging",),
    ("charging",),
    ("charging",),
    ("charging", "perfect"),
    ("casting",),
    ("waiting",),
    ("waiting", "bite"),
    ("waiting", "paused"),
    ("reeling",),
    ("reeling",),
    ("reeling", "reward"),
    ("reward",),
    (),
    ("recovery",),
    ("idle",),
    ("idle",),
)
FILL = (54, 202, 84)
EMPTY = (55, 66, 82)
TARGET = (25, 189, 239)


def color_bounds(color: tuple[int, int, int]) -> dict[str, list[int]]:
    return {
        "low": [max(0, c - 28) for c in color],
        "high": [min(255, c + 28) for c in color],
    }


def scene(index: int, tiles: dict[SignalName, Image]) -> Image:
    image = np.full((HEIGHT, WIDTH, 3), 25, dtype=np.uint8)
    for name in SEQUENCE[index]:
        x, y = POSITIONS[name]
        x += 24 * (index % 3)
        y += 8 * (index % 2)
        image[y : y + TILE_HEIGHT, x : x + TILE_WIDTH] = tiles[name]
        if name == "charging":
            left, top = x + TILE_WIDTH + 4, y - 12
            bar = image[top : top + 80, left : left + 20]
            bar[:] = EMPTY
            length = {1: 0, 2: 28, 3: 80, 4: 60}[index]
            bar[80 - length :] = FILL
            if index in (2, 4):
                bar[14:30, :6] = TARGET
        elif name == "reeling":
            bar = image[y + 32 : y + 48, x : x + 160]
            bar[:] = EMPTY
            bar[:, :104] = FILL
            if index == 10:
                bar[:, 52:72] = (205, 5, 180)
    return image


def make_simulation(folder: Path) -> None:
    folder.mkdir(parents=True)
    signals: dict[str, dict[str, object]] = {}
    tiles: dict[SignalName, Image] = {}
    for name, label in LABELS.items():
        tile = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 45, dtype=np.uint8)
        cv2.putText(tile, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250,) * 3, 1)
        tiles[name] = tile
        filename = f"template-{name}.png"
        write_png(folder / filename, tile)
        x, y = POSITIONS[name]
        signals[name] = {
            "template": filename,
            "threshold": 0.85,
            "search": [
                x / WIDTH,
                y / HEIGHT,
                (TILE_WIDTH + 56) / WIDTH,
                (TILE_HEIGHT + 12) / HEIGHT,
            ],
        }
    signals["charging"]["bar"] = {
        "box": [(TILE_WIDTH + 4) / TILE_WIDTH, -0.5, 20 / TILE_WIDTH, 80 / TILE_HEIGHT],
        "direction": "up",
        "fill": color_bounds(FILL),
        "empty": color_bounds(EMPTY),
        "target": color_bounds(TARGET),
    }
    signals["reeling"]["bar"] = {
        "box": [0, 32 / TILE_HEIGHT, 160 / TILE_WIDTH, 16 / TILE_HEIGHT],
        "direction": "right",
        "fill": color_bounds(FILL),
        "empty": color_bounds(EMPTY),
    }
    (folder / "profile.json").write_text(
        json.dumps({"width": WIDTH, "height": HEIGHT, "signals": signals}, indent=2),
        encoding="utf-8",
    )
    writer = cv2.VideoWriter(
        str(folder / "fishing.mp4"),
        cv2.VideoWriter.fourcc(*"mp4v"),
        20,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        writer.release()
        raise OSError("Não foi possível criar a gravação simulada em MP4")
    try:
        for index in range(len(SEQUENCE)):
            image = scene(index, tiles)
            write_png(folder / f"frame-{index:06d}.png", image)
            writer.write(image)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera gravação e capturas de pesca simulada"
    )
    parser.add_argument("folder", type=Path, help="novo diretório para as amostras")
    make_simulation(parser.parse_args().folder)
