"""Janela própria, executada em outro processo para a regressão FISH-010."""

import ctypes as ct
import json
import os
import sys
import tkinter as tk
from ctypes import wintypes as w
from pathlib import Path

import cv2

from autofarm.fishing_bench import HEIGHT, WIDTH, scene_images
from autofarm.foreground_bench import prepare_tcl
from autofarm.win32_context import bind, desktops, token
from autofarm.win32_mouse import Win32Mouse


def main(directory: Path, desktop: str) -> None:
    if desktop not in ("hidden", "conventional"):
        user = ct.WinDLL("user32", use_last_error=True)
        open_desktop = bind(
            user, "OpenDesktopW", [w.LPCWSTR, w.DWORD, w.BOOL, w.DWORD], w.HANDLE
        )
        set_desktop = bind(user, "SetThreadDesktop", [w.HANDLE], w.BOOL)
        handle = open_desktop(desktop, 0, False, 0x0083)
        if not handle or not set_desktop(handle):
            raise ct.WinError(ct.get_last_error())

    prepare_tcl()
    # A distribuição portátil também pode exigir o caminho explícito de Tk.
    tk_library = Path(sys.base_prefix) / "tcl" / f"tk{tk.TkVersion}"
    if (tk_library / "tk.tcl").is_file():
        os.environ.setdefault("TK_LIBRARY", str(tk_library))
    root = tk.Tk()
    root.withdraw()
    root.title("AutoFarm FISH-010")
    root.geometry(f"{WIDTH}x{HEIGHT}+30+50")
    root.resizable(False, False)
    panel = tk.Canvas(root, highlightthickness=0)
    panel.pack(fill="both", expand=True)
    sentinel = tk.Toplevel(root)
    sentinel.title("AutoFarm FISH-010 - sentinela")
    sentinel.withdraw()
    sentinel.geometry("300x400+30+50")
    images = {}
    if desktop != "hidden":
        for name, image in scene_images().items():
            ok, png = cv2.imencode(".png", image)
            assert ok
            images[name] = tk.PhotoImage(master=panel, format="png", data=png.tobytes())
        root.deiconify()
    scene = "ready"
    picture = panel.create_image(0, 0, anchor="nw", image=images.get(scene))
    root.update()
    mouse = Win32Mouse(root.winfo_id())
    guard = Win32Mouse(sentinel.winfo_id())
    if desktop != "hidden":
        root.focus_force()
        root.update()

    with (directory / "events.jsonl").open("w", encoding="utf-8") as journal:

        def receive(window: str, kind: str, tag: int) -> None:
            nonlocal scene
            if not tag:
                return
            journal.write(json.dumps([window, kind, tag]) + "\n")
            journal.flush()
            if (
                window == "target"
                and kind == "left_up"
                and scene in ("ready", "reeling")
            ):
                scene = "reeling" if scene == "ready" else "reward"
                panel.itemconfigure(picture, image=images[scene])

        close_target = mouse.observe(
            panel.winfo_id(), lambda kind, _point, tag: receive("target", kind, tag)
        )
        close_guard = guard.observe(
            sentinel.winfo_id(),
            lambda kind, _point, tag: receive("sentinel", kind, tag),
        )

        commands = directory / "command"
        last_command = ""

        def request_close() -> None:
            (directory / "close-request").touch()

        if desktop == "conventional":
            root.protocol("WM_DELETE_WINDOW", request_close)

        def poll() -> None:
            nonlocal last_command, scene
            if commands.exists():
                command = commands.read_text(encoding="utf-8")
                if command != last_command:
                    last_command = command
                    if command == "quit":
                        root.quit()
                        return
                    if command == "close":
                        request_close()
                    if command == "blur":
                        sentinel.deiconify()
                        sentinel.focus_force()
                    if command in ("ready", "reset"):
                        sentinel.withdraw()
                        root.focus_force()
                        scene = "ready"
                        panel.itemconfigure(picture, image=images[scene])
                    if command == "reset":
                        commands.unlink()
            root.after(10, poll)

        ready = directory / "window.pending"
        (directory / "environment.json").write_text(
            json.dumps({"desktop": desktops(), "token": token()}), encoding="utf-8"
        )
        ready.write_text(json.dumps([mouse.hwnd, os.getpid()]), encoding="utf-8")
        ready.replace(directory / "window.json")
        root.after(10, poll)
        try:
            root.mainloop()
        finally:
            close_guard()
            close_target()
            root.destroy()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
