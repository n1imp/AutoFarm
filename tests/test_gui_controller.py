import sys
from pathlib import Path

import pytest

from autofarm.gui_controller import (
    Target,
    client_point,
    confirmed,
    foreground_args,
    unique_target,
)
from autofarm.release_paths import ReleasePaths


def test_target_requires_one_valid_window() -> None:
    first = Target(1, 100, Path("RobloxPlayerBeta.exe"))
    no_window = Target(2, 0, first.exe)
    assert unique_target([no_window, first]) == first
    with pytest.raises(ValueError, match="Nenhum"):
        unique_target([no_window])
    with pytest.raises(ValueError, match="2 processos"):
        unique_target([first, Target(3, 101, first.exe)])


@pytest.mark.parametrize(
    ("box", "text", "expected"),
    [(False, "CONFIRMO", False), (True, "confirmo", False), (True, "CONFIRMO", True)],
)
def test_confirmation(box: bool, text: str, expected: bool) -> None:
    assert confirmed(box, text) is expected


def test_client_coordinates_use_exclusive_right_and_bottom() -> None:
    rect = (0, 0, 640, 360)
    assert client_point((0, 0), rect) == (0, 0)
    assert client_point((639, 359), rect) == (639, 359)
    for point in ((-1, 0), (0, -1), (640, 0), (0, 360)):
        with pytest.raises(ValueError, match="área cliente"):
            client_point(point, rect)


def test_foreground_arguments(tmp_path: Path) -> None:
    target = Target(123, 0xABC, tmp_path / "Roblox Player/RobloxPlayerBeta.exe")
    config = tmp_path / "my config.json"
    patterns = tmp_path / "patterns.json"
    config.touch()
    patterns.touch()
    close = tmp_path / "request stop"
    args = foreground_args(
        target,
        (20, 30),
        config=config,
        patterns=patterns,
        cycles="12",
        timeout="60",
        focus_wait="30",
        stochastic=True,
        seed="0",
        close_request=str(close),
    )
    assert args == [
        "--hwnd",
        "2748",
        "--pid",
        "123",
        "--exe",
        str(target.exe),
        "--authorized",
        "--point",
        "20",
        "30",
        "--config",
        str(config),
        "--patterns",
        str(patterns),
        "--cycles",
        "12",
        "--timeout",
        "60",
        "--focus-wait",
        "30",
        "--stochastic",
        "--seed",
        "0",
        "--close-request",
        str(close),
    ]
    close.touch()
    with pytest.raises(ValueError, match="já existe"):
        foreground_args(
            target, (20, 30), config=config, patterns=patterns, close_request=str(close)
        )


def test_frozen_paths_copy_missing_examples_only(tmp_path: Path) -> None:
    app = tmp_path / "app"
    bundle = app / "_internal"
    bundled_examples = bundle / "examples"
    bundled_examples.mkdir(parents=True)
    (bundled_examples / "a.json").write_text("original")
    (bundled_examples / "b.json").write_text("other")
    manifest = bundle / "manifest.json"
    manifest.touch()
    paths = ReleasePaths(app, bundle)
    paths.prepare_examples()
    editable = app / "examples/a.json"
    assert editable.read_text() == "original"
    editable.write_text("edited")
    (app / "examples/b.json").unlink()
    paths.prepare_examples()
    assert editable.read_text() == "edited"
    assert (app / "examples/b.json").read_text() == "other"
    assert paths.resource("examples/a.json") == editable
    assert paths.resource("manifest.json") == manifest
    assert paths.pattern_manifest(editable, "../manifest.json") == manifest
    adjacent = app / "manifest.json"
    adjacent.touch()
    assert paths.pattern_manifest(editable, "../manifest.json") == adjacent
    assert paths.manifest_asset(adjacent, "assets/fishing/ready.png") == (
        bundle / "assets/fishing/ready.png"
    )


def test_development_paths_resolve_from_project(tmp_path: Path) -> None:
    paths = ReleasePaths(tmp_path, tmp_path)
    paths.prepare_examples()
    assert not (tmp_path / "examples").exists()
    assert paths.resource("references/ready.png") == tmp_path / "references/ready.png"


def test_pyinstaller_layout_resolves_from_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = tmp_path / "AutoFarm"
    bundle = app / "_internal"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(app / "AutoFarm.exe"))
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    assert ReleasePaths.current() == ReleasePaths(app, bundle)


def test_empty_command_dispatches_to_gui(monkeypatch: pytest.MonkeyPatch) -> None:
    from autofarm import gui
    from autofarm.__main__ import main

    monkeypatch.setattr(gui, "main", lambda: 42)
    assert main([]) == 42
