from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Annotated, Literal, Self, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from autofarm.fishing import FishingPerception, Image, Unit, read_image
from autofarm.frames import Frame
from autofarm.models import (
    AMBIGUOUS_FISHING_PATTERN,
    FishingObservation,
    FishingPhase,
    FishingSignal,
    PixelBox,
    StrictModel,
)
from autofarm.release_paths import ReleasePaths

Pattern = Literal["ready", "charging", "perfect", "reeling", "stop", "escape"]
Detector = Literal[
    "ready", "charging", "perfect", "reeling", "stop", "escape", "reward"
]
ALL_DETECTORS: tuple[Detector, ...] = (
    "perfect",
    "ready",
    "charging",
    "reeling",
    "stop",
    "escape",
    "reward",
)
RelativeBox = tuple[Unit, Unit, Unit, Unit]
Scale = Annotated[float, Field(ge=0.45, le=1.8)]
Features = NDArray[np.float32]
WIDTH, HEIGHT = 960, 540
PATTERN_PHASES: dict[Pattern, FishingPhase] = {
    "ready": FishingPhase.IDLE,
    "charging": FishingPhase.CHARGING,
    "perfect": FishingPhase.CASTING,
    "reeling": FishingPhase.REELING,
    "stop": FishingPhase.UNKNOWN,
    "escape": FishingPhase.RECOVERY,
}


class ReferenceCrop(StrictModel):
    file: str
    source: str
    source_size: tuple[int, int]
    crop_xyxy: tuple[int, int, int, int]
    role: Literal["candidate_template", "example_only"]

    @model_validator(mode="after")
    def fits_source(self) -> Self:
        x1, y1, x2, y2 = self.crop_xyxy
        width, height = self.source_size
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Recorte fora da captura original")
        return self


class ReferenceManifest(StrictModel):
    schema_version: Literal[2]
    source: str
    status: str
    templates: tuple[ReferenceCrop, ...]
    notes: tuple[str, ...] = ()


def pixels(box: RelativeBox, width: int, height: int) -> PixelBox:
    x, y, w, h = box
    left, top = round(x * width), round(y * height)
    return left, top, round((x + w) * width) - left, round((y + h) * height) - top


class PatternSettings(StrictModel):
    file: str = Field(min_length=1)
    search: RelativeBox
    feature: RelativeBox = (0, 0, 1, 1)
    threshold: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def boxes_fit(self) -> Self:
        for x, y, w, h in (self.search, self.feature):
            if w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
                raise ValueError("Região proporcional fora do quadro")
        return self


class PatternProfile(StrictModel):
    manifest: str = Field(min_length=1)
    scales: tuple[Scale, ...] = Field(min_length=1, max_length=15)
    patterns: dict[Pattern, PatternSettings]
    assisted_reeling_threshold: float = Field(gt=0, le=1)
    reward_search: RelativeBox

    @model_validator(mode="after")
    def defines_required_patterns(self) -> Self:
        if not (PATTERN_PHASES.keys() - {"charging", "escape"} <= self.patterns.keys()):
            raise ValueError(
                "O perfil precisa dos padrões ready, perfect, reeling e stop"
            )
        x, y, w, h = self.reward_search
        if w <= 0 or h <= 0 or x + w > 1 or y + h > 1:
            raise ValueError("Região proporcional de recompensa fora do quadro")
        if self.assisted_reeling_threshold >= self.patterns["reeling"].threshold:
            raise ValueError(
                "O limiar de Clique Rápido assistido deve ser menor que o principal"
            )
        return self


def highpass(gray: Image) -> Features:
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    return cast(Features, cv2.subtract(gray, blurred, dtype=cv2.CV_32F))


@dataclass(frozen=True, slots=True)
class TemplateVariant:
    detail: Features
    mask: Image
    coarse: Features


@dataclass(frozen=True, slots=True)
class ScanMeasurement:
    observation: FishingObservation
    preprocessing_ns: int
    recognition_ns: int


def match(
    scene: Features,
    search: PixelBox,
    variants: list[TemplateVariant],
) -> tuple[float, PixelBox | None]:
    x, y, w, h = search
    if min(w, h) < 2:
        return 0.0, None
    roi = scene[y : y + h, x : x + w]
    cw, ch = w // 2, h // 2
    coarse = cv2.resize(roi, (cw, ch), interpolation=cv2.INTER_AREA)
    proposals = []
    for index, variant in enumerate(variants):
        th, tw = variant.detail.shape
        dh, dw = variant.coarse.shape
        if th > h or tw > w or dh > ch or dw > cw:
            continue
        candidates = cv2.matchTemplate(coarse, variant.coarse, cv2.TM_CCORR_NORMED)
        for _ in range(3):
            _, coarse_score, _, (sx, sy) = cv2.minMaxLoc(candidates)
            if coarse_score <= 0.10:
                break
            proposals.append((coarse_score, index, sx, sy))
            candidates[max(0, sy - 4) : sy + 5, max(0, sx - 4) : sx + 5] = -1
    # shortcut: refina os melhores picos da grade; rever com padrões reais sobrepostos.
    proposals.sort(key=lambda proposal: -proposal[0])
    best, box = 0.0, None
    for _, index, sx, sy in proposals[:12]:
        variant = variants[index]
        th, tw = variant.detail.shape
        px, py = round(sx * w / cw), round(sy * h / ch)
        lx, ly = max(0, px - 5), max(0, py - 5)
        rx, ry = min(w, px + tw + 5), min(h, py + th + 5)
        if rx - lx < tw or ry - ly < th:
            continue
        response = cv2.matchTemplate(
            roi[ly:ry, lx:rx], variant.detail, cv2.TM_CCORR_NORMED, mask=variant.mask
        )
        response[~np.isfinite(response) | (np.abs(response) > 1.001)] = -1
        _, score, _, (ox, oy) = cv2.minMaxLoc(response)
        if score > best:
            best, box = min(1.0, score), (x + lx + ox, y + ly + oy, tw, th)
    return best, box


def reward_structure(gray: Image, hsv: Image, search: PixelBox) -> PixelBox | None:
    # A apresentação combina uma silhueta central grande e uma legenda abaixo.
    left, top, width, height = search
    right, bottom = left + width, top + height
    region = gray[top:bottom, left:right]
    dark = cv2.inRange(region, 0, 55)
    pale = cv2.inRange(hsv, (0, 0, 155), (179, 75, 255))
    outlined = cv2.bitwise_and(pale, cv2.dilate(dark, np.ones((5, 5), np.uint8)))
    # Join adjacent glyphs without merging the caption with nearby particles.
    words = cv2.morphologyEx(outlined, cv2.MORPH_CLOSE, np.ones((3, 17), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(words)
    captions = [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats[1:]
        if 104 <= w <= 360
        and 8 <= h <= 36
        and area >= 3 * w
        and abs(left + x + w / 2 - WIDTH / 2) <= 105
    ]
    if not captions:
        return None

    captions.sort(key=lambda candidate: -candidate[2])
    # Bridge gaps in low-contrast icon outlines while keeping the caption gates.
    for mask, size in ((dark, 5), (cv2.inRange(region, 0, 66), 7)):
        kernel = np.ones((size, size), np.uint8)
        silhouette = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cx, cy, cw, ch in captions:
            for contour in contours:
                x, y, w, h = map(int, cv2.boundingRect(contour))
                if (
                    55 <= w <= 185
                    and 55 <= h <= 185
                    and 0.55 <= w / h <= 1.8
                    and cv2.contourArea(contour) >= 0.30 * w * h
                    and -5 <= cy - (y + h) <= 48
                    and abs(x + w / 2 - cx - cw / 2) <= 32
                ):
                    start = min(x, cx)
                    width = max(x + w, cx + cw) - start
                    return left + start, top + y, width, cy + ch - y
    return None


class AdaptiveFishingPerception:
    def __init__(self, profile: PatternProfile, manifest_path: Path) -> None:
        self.profile = profile
        self.detectors = tuple(
            name
            for name in ALL_DETECTORS
            if name == "reward" or name in profile.patterns
        )
        manifest = ReferenceManifest.model_validate_json(manifest_path.read_bytes())
        crops = {
            entry.file: entry
            for entry in manifest.templates
            if entry.role == "candidate_template"
        }
        self._variants: dict[Pattern, list[TemplateVariant]] = {}
        paths = ReleasePaths.current()
        for name, settings in sorted(profile.patterns.items()):
            if settings.file not in crops:
                raise ValueError(
                    f"Referência sem proveniência de modelo: {settings.file}"
                )
            entry = crops[settings.file]
            image = read_image(paths.manifest_asset(manifest_path, entry.file))
            height, width = image.shape[:2]
            x1, y1, x2, y2 = entry.crop_xyxy
            if (width, height) != (x2 - x1, y2 - y1):
                raise ValueError(f"Dimensões divergentes do recorte: {entry.file}")
            x, y, w, h = pixels(settings.feature, width, height)
            variants = []
            sizes = set()
            for scale in sorted(set(profile.scales)):
                source_w, source_h = entry.source_size
                tw = max(2, round(w * WIDTH * scale / source_w))
                th = max(2, round(h * HEIGHT * scale / source_h))
                if (tw, th) in sizes:
                    continue
                sizes.add((tw, th))
                template = cv2.resize(
                    image[y : y + h, x : x + w], (tw, th), interpolation=cv2.INTER_AREA
                )
                hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
                if name == "escape":
                    foreground = cv2.bitwise_or(
                        cv2.inRange(hsv, (0, 110, 150), (12, 255, 255)),
                        cv2.inRange(hsv, (168, 110, 150), (179, 255, 255)),
                    )
                elif name == "perfect":
                    foreground = cv2.inRange(hsv, (24, 35, 145), (87, 255, 255))
                else:
                    foreground = cv2.inRange(hsv, (0, 0, 145), (179, 80, 255))
                mask = cast(Image, cv2.dilate(foreground, np.ones((5, 5), np.uint8)))
                gray = cast(Image, cv2.cvtColor(template, cv2.COLOR_BGR2GRAY))
                if cv2.countNonZero(mask) >= 12:
                    detail = highpass(gray)
                    dims = max(2, (tw + 1) // 2), max(2, (th + 1) // 2)
                    coarse = cv2.resize(detail, dims, interpolation=cv2.INTER_AREA)
                    stencil = cv2.resize(mask, dims, interpolation=cv2.INTER_AREA)
                    variants.append(
                        TemplateVariant(detail, mask, coarse * (stencil != 0))
                    )
            if not variants:
                raise ValueError(f"Referência sem traços suficientes: {entry.file}")
            self._variants[name] = variants

    @classmethod
    def load(cls, path: Path) -> Self:
        profile = PatternProfile.model_validate_json(path.read_bytes())
        return cls(
            profile, ReleasePaths.current().pattern_manifest(path, profile.manifest)
        )

    def scan(self, frame: Frame) -> FishingObservation:
        return self.scan_profiled(frame).observation

    def scan_profiled(
        self,
        frame: Frame,
        *,
        detectors: tuple[Detector, ...] = ALL_DETECTORS,
        verify: tuple[FishingPhase, ...] = (),
    ) -> ScanMeasurement:
        started = perf_counter_ns()
        height, width = frame.image.shape[:2]
        image = cv2.resize(frame.image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cast(Image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        preprocessing_ns = perf_counter_ns() - started
        scene = None
        raw: dict[Pattern, tuple[float, PixelBox | None]] = {}
        reward_box = None
        reward_checked = False

        def search(names: tuple[Detector, ...]) -> None:
            nonlocal scene, preprocessing_ns, reward_box, reward_checked
            searches = {
                name: pixels(settings.search, WIDTH, HEIGHT)
                for name in names
                if name != "reward"
                and name not in raw
                and (settings := self.profile.patterns.get(name)) is not None
            }
            stop_search = None
            if (
                "stop" in searches
                and not all(name in names for name in self.detectors)
                and ("reeling" in raw or "reeling" in names[: names.index("stop")])
            ):
                stop_search = searches.pop("stop")

            reward_input = None
            if "reward" in names and not reward_checked:
                reward_checked = True
                bounds = pixels(self.profile.reward_search, WIDTH, HEIGHT)
                x, y, w, h = bounds
                if w and h:
                    before = perf_counter_ns()
                    hsv = cast(
                        Image,
                        cv2.cvtColor(image[y : y + h, x : x + w], cv2.COLOR_BGR2HSV),
                    )
                    preprocessing_ns += perf_counter_ns() - before
                    reward_input = (hsv, bounds)
            if searches and scene is None:
                before = perf_counter_ns()
                scene = highpass(gray)
                preprocessing_ns += perf_counter_ns() - before

            reward_job = (
                pool.submit(reward_structure, gray, *reward_input)
                if reward_input is not None
                else None
            )
            if scene is not None:
                jobs = {
                    name: pool.submit(match, scene, bounds, self._variants[name])
                    for name, bounds in searches.items()
                }
                # PARAR depends on the current reeling score in a contextual scan.
                if stop_search is not None:
                    score, _ = raw.get("reeling") or jobs["reeling"].result()
                    if (
                        self.profile.assisted_reeling_threshold
                        <= score
                        < self.profile.patterns["reeling"].threshold
                    ):
                        jobs["stop"] = pool.submit(
                            match, scene, stop_search, self._variants["stop"]
                        )
                raw.update((name, job.result()) for name, job in jobs.items())
            if reward_job is not None:
                reward_box = reward_job.result()

        with ThreadPoolExecutor(max_workers=3) as pool:
            search(detectors)
            observation = self._observation(
                raw, reward_box, reward_checked, width, height
            )
            if observation.phase in verify:
                search(ALL_DETECTORS)
                observation = self._observation(
                    raw, reward_box, reward_checked, width, height
                )
        recognition_ns = perf_counter_ns() - started - preprocessing_ns
        return ScanMeasurement(observation, preprocessing_ns, recognition_ns)

    def _observation(
        self,
        raw: dict[Pattern, tuple[float, PixelBox | None]],
        reward_box: PixelBox | None,
        reward_checked: bool,
        width: int,
        height: int,
    ) -> FishingObservation:
        thresholds = {
            name: pattern.threshold for name, pattern in self.profile.patterns.items()
        }
        reeling_score, reeling_box = raw.get("reeling", (0.0, None))
        stop_score, stop_box = raw.get("stop", (0.0, None))
        assist = False
        if (
            self.profile.assisted_reeling_threshold
            <= reeling_score
            < thresholds["reeling"]
            and reeling_box
            and stop_box
            and stop_score >= thresholds["stop"]
        ):
            x, y, w, h = reeling_box
            sx, sy, _, _ = stop_box
            assist = 1.25 * w <= sx - x <= 3.5 * w and -0.3 * h <= sy - y <= 3 * h
        if assist:
            thresholds["reeling"] = self.profile.assisted_reeling_threshold

        def native(box: PixelBox | None) -> PixelBox | None:
            if box is None:
                return None
            x, y, w, h = box
            left, top = x * width // WIDTH, y * height // HEIGHT
            right, bottom = (
                round((x + w) * width / WIDTH),
                round((y + h) * height / HEIGHT),
            )
            return left, top, right - left, bottom - top

        signals = []
        phases = set()
        for name, (score, box) in sorted(raw.items()):
            threshold = thresholds[name]
            accepted = score >= threshold and box is not None
            signals.append(
                FishingSignal(name, score, threshold, native(box) if accepted else None)
            )
            if accepted and name != "stop":
                phases.add(PATTERN_PHASES[name])
        if reward_checked:
            signals.append(
                FishingSignal(
                    "reward", float(reward_box is not None), 1.0, native(reward_box)
                )
            )
        if reward_box:
            phases.add(FishingPhase.REWARD)
        if len(phases) != 1:
            reason = (
                "no_pattern"
                if len(signals) == len(self.detectors)
                else "partial_no_pattern"
            )
            if phases:
                reason = AMBIGUOUS_FISHING_PATTERN
            return FishingObservation(FishingPhase.UNKNOWN, reason, tuple(signals))
        phase = next(iter(phases))
        reason = (
            "reeling_with_stop"
            if phase is FishingPhase.REELING and assist
            else "visual_pattern"
        )
        return FishingObservation(
            phase, reason, tuple(signals), perfect=phase is FishingPhase.CASTING
        )


def load_detector(
    path: Path, *, adaptive: bool
) -> FishingPerception | AdaptiveFishingPerception:
    return (
        AdaptiveFishingPerception.load(path)
        if adaptive
        else FishingPerception.load(path)
    )
