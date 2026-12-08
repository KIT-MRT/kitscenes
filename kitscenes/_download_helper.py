"""Internal helpers shared by the KITScenes download CLI."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from pathlib import Path
from typing import Optional

from kitscenes.download import archives

_MANIFEST = "data/sequence_archives.csv"


class VersionConflict(ValueError):
    """The root holds another version of the dataset than asked for."""


class Hub:
    """The HuggingFace dataset repo (tests stand in for it)."""

    def __init__(self, repo_id: str) -> None:
        self.repo_id = repo_id

    def resolve(self, revision: Optional[str]) -> str:
        """The commit SHA of *revision* (a branch, tag or SHA; None: the default branch)."""
        import huggingface_hub

        return huggingface_hub.HfApi().dataset_info(self.repo_id, revision=revision).sha

    def download(self, filename: str, revision: Optional[str], local_dir: Path) -> Path:
        import huggingface_hub

        return Path(huggingface_hub.hf_hub_download(
            repo_id=self.repo_id, repo_type="dataset", filename=filename, revision=revision, local_dir=local_dir,
        ))


@dataclasses.dataclass
class _Manifest:
    """The manifest a download works with, and what it changes in the root."""

    rows: list[dict]
    files: list[archives.ArchiveFile]
    revision: Optional[str]
    staged: Optional[Path] = None
    changed: list[archives.ArchiveFile] = dataclasses.field(default_factory=list)
    record: bool = False


def _read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _manifest(root: Path, repo_id: str, *, revision: Optional[str] = None, update: bool = False,
              hub: Optional[Hub] = None, workdir: Path) -> _Manifest:
    """The manifest for *root*, and the revision its files come from; nothing in *root* changes."""
    hub = hub or Hub(repo_id)
    local = root / _MANIFEST
    info = archives.read_dataset_info(root)
    if info is not None and info.get("repo_id") not in (None, repo_id):
        raise VersionConflict(f"{root} holds {info['repo_id']}, not {repo_id}: use another root.")
    pinned = info.get("revision") if info else None
    want = pinned
    if revision is not None or update or (pinned is None and not local.is_file()):
        want = hub.resolve(revision)
        if pinned is not None and want != pinned and not update:
            raise VersionConflict(
                f"{root} holds revision {pinned[:12]} of {repo_id}; you asked for {want[:12]}. "
                "Add --update to move the whole root to it, or use another root.")
        if pinned is None and local.is_file() and not update:
            raise VersionConflict(f"{root} has an unpinned manifest; add --update to pin it to {want[:12]}.")
    local_sha = archives.sha256_file(local) if local.is_file() else None
    fresh = want is not None and (
        local_sha is None or want != pinned or (info is not None and info.get("manifest_sha256") != local_sha))
    staged = Path(hub.download(_MANIFEST, want, workdir)) if fresh else None
    rows = _read_rows(staged or local)
    try:
        archives.check_manifest(rows)
    except archives.UnsupportedRelease as err:
        raise VersionConflict(f"revision {str(want)[:12]}: {err}") from None
    files = archives.parse_manifest(rows)
    changed = []
    if staged is not None and local_sha is not None:
        try:
            old = {r["archive_path"]: r["archive_sha256"] for r in _read_rows(local)}
        except (KeyError, csv.Error):
            old = {}
        changed = [f for f in files if old.get(f.path, f.sha256) != f.sha256]
    return _Manifest(rows, files, want, staged, changed, record=bool(rows) and (fresh or info is None))


def _gb(files) -> float:
    return sum(f.size for f in files) / 1000 ** 3


def _area_index(root: Path, manifest: _Manifest, hub: Hub, download_one, workdir: Path) -> Optional[dict]:
    """The release's aerial area index (scene -> area): the root's copy if it is current, else fetched."""
    entry = next((f for f in manifest.files if f.path == archives.AREA_INDEX_PATH), None)
    if entry is None:
        return None
    changed = {f.path for f in manifest.changed}
    if entry.path not in changed and archives.is_complete(root, entry):
        path = root / entry.path
    elif download_one is not None:
        path = Path(download_one(entry, workdir))
    else:
        path = hub.download(entry.path, manifest.revision, workdir)
    return json.loads(Path(path).read_text())


def _aerial_conflict(args: argparse.Namespace) -> Optional[str]:
    """The error for conflicting aerial feature flags, else None."""
    off = [f for f, on in (("--no-aerial-features", getattr(args, "no_aerial_features", False)),
                           ("--no-aerial", getattr(args, "no_aerial", False))) if on]
    if getattr(args, "aerial_features", False) and off:
        return f"--aerial-features asks for the aerial features, {' and '.join(off)} leaves them out: give one"
    return None


def _aerial_flags(args: argparse.Namespace, filtered: bool) -> dict:
    """Return the aerial tile/feature flags for archive selection."""
    conflict = _aerial_conflict(args)
    if conflict:
        raise ValueError(conflict)
    features = not (args.no_aerial or args.no_aerial_features) and (args.aerial_features or not filtered)
    return {"aerial_tiles": not args.no_aerial, "aerial_features": features}