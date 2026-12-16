import sys
from pathlib import Path
from threading import Event
from tkinter import ttk
from unittest.mock import Mock

import pytest

from autofarm.gui import App
from autofarm.gui_controller import (
    ForegroundOptions,
    Target,
    client_point,
    foreground_options,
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


def test_foreground_form_has_one_prepare_button_and_no_confirmation_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = App.__new__(App)
    app.session_status = app.target_text = app.point_text = app.counts = app.rewards = (
        Mock()
    )
    app.continue_without_reward = app.stochastic = Mock()
    labels: list[str] = []
    buttons = Mock(return_value=Mock())
    monkeypatch.setattr(ttk, "Button", buttons)
    monkeypatch.setattr(ttk, "Label", Mock(return_value=Mock()))
    checkboxes = Mock(return_value=Mock())
    monkeypatch.setattr(ttk, "Checkbutton", checkboxes)
    monkeypatch.setattr(app, "example", str)
    monkeypatch.setattr(
        app, "field", lambda _page, _row, label, *_: labels.append(label)
    )
    app.build_foreground(Mock())
    assert [call.kwargs["text"] for call in buttons.call_args_list] == [
        "Preparar e iniciar",
        "Pausar",
        "Retomar",
    ]
    assert buttons.call_args_list[0].kwargs["command"] == app.start_foreground
    assert "Espera pelo foco (s)" in labels
    assert all("CONFIRMO" not in label for label in labels)
    assert [call.kwargs["text"] for call in checkboxes.call_args_list] == [
        "Continuar pescando mesmo sem receber recompensa",
        "Perfil estocástico (experimental)",
    ]
    app.job = app.session = None
    app.closing = False
    app.dpi_error = ""
    app.session_state = "stopped"
    app.other_buttons = []
    app.stop = Event()
    app.stop_button = Mock()
    app.refresh_buttons()
    buttons.return_value.configure.assert_any_call(state="normal")


def test_client_coordinates_use_exclusive_right_and_bottom() -> None:
    rect = (0, 0, 640, 360)
    assert client_point((0, 0), rect) == (0, 0)
    assert client_point((639, 359), rect) == (639, 359)
    for point in ((-1, 0), (0, -1), (640, 0), (0, 360)):
        with pytest.raises(ValueError, match="área cliente"):
            client_point(point, rect)


def test_foreground_options(tmp_path: Path) -> None:
    config = tmp_path / "my config.json"
    patterns = tmp_path / "patterns.json"
    config.touch()
    patterns.touch()
    close = tmp_path / "request stop"
    options = foreground_options(
        config=config,
        patterns=patterns,
        cycles="12",
        timeout="60",
        focus_wait="30",
        stochastic=True,
        seed="0",
        close_request=str(close),
        continue_without_reward=True,
    )
    assert options == ForegroundOptions(
        config, patterns, 12, 60, 30, True, 0, close, True
    )
    close.touch()
    with pytest.raises(ValueError, match="já existe"):
        foreground_options(config=config, patterns=patterns, close_request=str(close))
    with pytest.raises(ValueError, match="Espera pelo foco"):
        foreground_options(config=config, patterns=patterns, focus_wait="0")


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
