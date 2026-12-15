"""Localização dos recursos do projeto e da distribuição portátil."""

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReleasePaths:
    app: Path
    bundle: Path

    @classmethod
    def current(cls) -> "ReleasePaths":
        if getattr(sys, "frozen", False):
            app = Path(sys.executable).resolve().parent
            return cls(app, Path(getattr(sys, "_MEIPASS", app)))
        project = Path(__file__).resolve().parents[1]
        return cls(project, project)

    def resource(self, relative: str) -> Path:
        adjacent = self.app / relative
        return adjacent if adjacent.exists() else self.bundle / relative

    def prepare_examples(self) -> None:
        if self.app == self.bundle:
            return
        source = self.bundle / "examples"
        destination = self.app / "examples"
        destination.mkdir(exist_ok=True)
        for original in source.rglob("*"):
            if original.is_file():
                editable = destination / original.relative_to(source)
                editable.parent.mkdir(parents=True, exist_ok=True)
                with original.open("rb") as data:
                    try:
                        output = editable.open("xb")
                    except FileExistsError:
                        continue
                    with output:
                        shutil.copyfileobj(data, output)

    def pattern_manifest(self, profile: Path, name: str) -> Path:
        local = profile.parent / name
        if (
            self.app != self.bundle
            and local.resolve() == self.app / "manifest.json"
            and profile.resolve().is_relative_to(self.app / "examples")
        ):
            return self.resource("manifest.json")
        return local

    def manifest_asset(self, manifest: Path, name: str) -> Path:
        local = manifest.parent / name
        if self.app != self.bundle and manifest == self.app / "manifest.json":
            return self.resource(name)
        return local


def example_default(name: str) -> Path:
    if getattr(sys, "frozen", False):
        return ReleasePaths.current().resource(f"examples/{name}")
    return Path("examples") / name
