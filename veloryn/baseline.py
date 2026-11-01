"""Persist/load a known-good baseline profile as JSON."""

from __future__ import annotations

import json

from .profiler import TableProfile


def save_baseline(profile: TableProfile, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(profile.to_dict(), fh, indent=2)


def load_baseline(path: str) -> TableProfile:
    with open(path) as fh:
        return TableProfile.from_dict(json.load(fh))
