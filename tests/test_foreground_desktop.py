import os
import sys

import pytest

pytestmark = [
    pytest.mark.desktop,
    pytest.mark.skipif(
        sys.platform != "win32" or os.environ.get("AUTOFARM_TEST_NATIVE") != "1",
        reason="controlled Win32 desktop opt-in",
    ),
]


def test_win32_guards_reject_an_invalid_window_and_a_window_without_focus() -> None:
    from autofarm.foreground_bench import run_benchmark
    from autofarm.win32_context import desktops

    original_desktop = desktops()
    result = run_benchmark(focus_wait=25, guards_only=True)
    assert result["guards"] == {
        "target_identity": "PASS",
        "invalid_handle": "REJECTED",
        "outside_point": "REJECTED",
        "focus_loss": "REJECTED",
        "focus_recovered": "PASS",
    }
    assert desktops() == original_desktop


def test_win32_actions_are_confirmed_only_by_the_controlled_window() -> None:
    from autofarm.foreground_bench import run_benchmark

    result = run_benchmark(samples=3, interval_ms=15, focus_wait=25)
    assert result["status"] == "PASS_CONTROLLED", result.get("error")
    assert result["receiver_events"] == 25
    assert result["outside_target_events"] == 0
    assert result["button_sequence_intact"] is True
    assert result["focus_loss_deferred_release"] is True
    assert result["emergency_confirmed"] is True
    assert result["button_states_after_release"] == dict.fromkeys(
        ("normal", "cancel_1", "cancel_2", "cancel_3", "emergency", "focus_loss"), ()
    )
    assert result["rejected"] == 2


def test_temporary_desktop_preserves_caller_with_a_live_worker_window() -> None:
    import ctypes as ct
    from ctypes import wintypes as w
    from threading import Event

    from autofarm.foreground_desktop import run_on_test_desktop
    from autofarm.win32_context import bind, desktops

    user = ct.WinDLL("user32", use_last_error=True)
    create = bind(
        user,
        "CreateWindowExW",
        [
            w.DWORD,
            w.LPCWSTR,
            w.LPCWSTR,
            w.DWORD,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            w.HWND,
            w.HMENU,
            w.HINSTANCE,
            w.LPVOID,
        ],
        w.HWND,
    )
    is_window = bind(user, "IsWindow", [w.HWND], w.BOOL)
    destroy = bind(user, "DestroyWindow", [w.HWND], w.BOOL)
    original = desktops()

    def open_window(_interrupt: Event) -> tuple[int, dict[str, object]]:
        # Uma janela de teste oculta mantém o desktop associado até a thread sair.
        handle = create(
            0,
            "STATIC",
            "AutoFarm FISH-006-R2",
            0x80000000,
            0,
            0,
            1,
            1,
            None,
            None,
            None,
            None,
        )
        if not handle:
            raise ct.WinError(ct.get_last_error())
        return int(handle), desktops()

    handle, active = run_on_test_desktop(open_window)
    try:
        assert active["thread"] != original["thread"]
        assert active["thread"] == active["input"]
        assert desktops() == original
        assert not is_window(handle)
    finally:
        if is_window(handle):
            destroy(handle)
