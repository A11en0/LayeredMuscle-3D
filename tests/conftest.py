"""Shared pytest configuration and artifact-dependency guards for LayeredMuscle-3D.

Pure unit and synthetic ``tmp_path`` tests run unconditionally in a fresh git
clone without any generated ``data/`` files. Tests that validate pre-generated
local artifacts under ``data/output/``, ``data/raw_patient/``,
``data/atlas_real/``, or ``data/atlas/`` are marked with ``@pytest.mark.artifact``
and skip cleanly with an actionable regeneration hint when those files are absent.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_F = TypeVar('_F', bound=Callable)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        'markers',
        'artifact: tests requiring pre-generated local data/ artifacts (skipped cleanly on a fresh clone)',
    )


def missing_paths(*rel_paths: str | Path) -> list[str]:
    """Return paths (relative to repository root) that do not currently exist."""
    missing: list[str] = []
    for rel in rel_paths:
        rel_path = Path(rel)
        target = rel_path if rel_path.is_absolute() else ROOT / rel_path
        if not target.exists():
            missing.append(str(rel))
    return missing


def _format_skip_reason(missing: list[str], hint: str | None) -> str:
    shown = ', '.join(missing[:3])
    if len(missing) > 3:
        shown += f' (+{len(missing) - 3} more)'
    message = f'Missing local artifact(s): {shown}.'
    if hint:
        return f'{message} Generate with: {hint}'
    return message


def artifact_marks(*rel_paths: str | Path, hint: str | None = None) -> list[pytest.MarkDecorator]:
    """Build ``[pytest.mark.artifact, pytest.mark.skipif(...)]`` marks for a test or ``pytest.param``."""
    absent = missing_paths(*rel_paths)
    return [
        pytest.mark.artifact,
        pytest.mark.skipif(bool(absent), reason=_format_skip_reason(absent, hint)),
    ]


def requires_paths(*rel_paths: str | Path, hint: str | None = None) -> Callable[[_F], _F]:
    """Decorate an artifact-backed test with ``@pytest.mark.artifact`` and a skipif guard."""
    marks = artifact_marks(*rel_paths, hint=hint)

    def decorator(func: _F) -> _F:
        for mark in reversed(marks):
            func = mark(func)
        return func

    return decorator
