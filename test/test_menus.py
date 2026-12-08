"""The interactive menus of ``kitscenes download`` and ``kitscenes-viewer``: argv, sizes, when they open."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("questionary")

from hub_fixture import make_hub  # noqa: E402
from kitscenes import cli  # noqa: E402
from kitscenes._download_helper import _manifest  # noqa: E402
from kitscenes._menu_helpers import available_splits, estimate_selection  # noqa: E402
from kitscenes.download_menu import DownloadMenu, DownloadOptions  # noqa: E402


def test_default_options_are_the_cli_defaults():
    assert DownloadOptions(root="/data/kitscenes").to_argv() == ["download", "/data/kitscenes"]


def test_options_to_argv():
    o = DownloadOptions(root="/r", splits=("val",), cities=("Karlsruhe",), lidar="hesai", where=("dark=true",),
                        modalities=("ring-cameras",), max_gb=10.0, dry_run=True, images="half", jobs=4,
                        no_aerial_features=True)
    assert o.to_argv() == ["download", "/r", "--splits", "val", "--cities", "Karlsruhe", "--lidar", "hesai",
                           "--where", "dark=true", "--components", "ring-cameras", "--max-gb", "10.0", "--dry-run",
                           "--images", "half", "--jobs", "4", "--no-aerial-features"]
    args = cli.build_parser().parse_args(o.to_argv())  # the CLI takes what the menu builds
    assert args.splits == ["val"] and args.images == "half" and args.jobs == 4 and args.no_aerial_features


def _menu_on_fake_hub(tmp_path: Path) -> DownloadMenu:
    hub = make_hub(tmp_path)
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    shutil.copyfile(hub / "data" / "sequence_archives.csv", root / "data" / "sequence_archives.csv")
    menu = DownloadMenu("KIT-MRT/KITScenes-Multimodal")
    menu.options.root = str(root)
    menu.manifest = _manifest(root, menu.repo_id, workdir=tmp_path / "work")  # a local, unpinned manifest
    return menu


def test_estimate_and_splits_from_the_manifest(tmp_path):
    menu = _menu_on_fake_hub(tmp_path)
    assert available_splits(menu) == ("val", "train", "test-e2e")  # the manifest's, in menu order
    gb_all, n_all = estimate_selection(menu)
    gb_train, n_train = estimate_selection(menu, DownloadOptions(root=menu.options.root, splits=("train",)))
    assert (n_all, n_train) == (3, 1) and 0 < gb_train < gb_all
    train = [f for f in menu.manifest.files if f.split == "train"]
    assert gb_train == pytest.approx(sum(f.size for f in train) / 1000 ** 3)
    none = DownloadOptions(root=menu.options.root, splits=("train",), modalities=("none",))
    assert estimate_selection(menu, none)[0] < gb_train  # no cameras and lidars


def test_menu_driven_by_keys(tmp_path, monkeypatch):
    """The whole menu with key presses: download all, defaults everywhere -> the CLI's default command."""
    pipe = pytest.importorskip("prompt_toolkit.input").create_pipe_input
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output import DummyOutput

    menu = _menu_on_fake_hub(tmp_path)
    root = menu.options.root
    monkeypatch.setenv("KITSCENES_ROOT", root)
    monkeypatch.setattr("kitscenes.download_menu.load_manifest", lambda m, path: None)  # keep the fake manifest
    down, up, enter = "\x1b[B", "\x1b[A", "\r"
    keys = [enter,                # $KITSCENES_ROOT: use this path
            down + down + enter,  # step 1: download all
            enter,                # cities: all
            up + enter,           # step 2: Finish (the last entry)
            up + enter]           # step 3: Finish
    with pipe() as inp, create_app_session(input=inp, output=DummyOutput()):
        import questionary

        real_ask = questionary.Question.ask

        def ask(self, *a, **kw):  # one prompt's keys at a time
            inp.send_text(keys.pop(0))
            return real_ask(self, *a, **kw)

        monkeypatch.setattr(questionary.Question, "ask", ask)
        assert menu.run() == ["download", root]
    assert not keys


def test_cli_menu_only_in_a_terminal(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr("kitscenes.download_menu.DownloadMenu.run", lambda self: opened.append(1))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit) as exc:  # a script: the usage error, no menu
        cli.main(["download"])
    assert exc.value.code == 2 and not opened
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert cli.main(["download"]) == 0 and opened  # a terminal: the menu; cancelled -> nothing, exit 0
    assert "cancelled" in capsys.readouterr().err


def test_viewer_start_menu_only_without_arguments(monkeypatch):
    viewer = pytest.importorskip("kitscenes_viewer.__main__")
    opened = []
    monkeypatch.setattr("kitscenes_viewer.start_menu.StartMenu.run", lambda self: opened.append(1))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys, "argv", ["kitscenes-viewer", "--help"])
    with pytest.raises(SystemExit):  # arguments on the command line (the console script): no menu
        viewer.main()
    assert not opened
    monkeypatch.setattr(sys, "argv", ["kitscenes-viewer"])
    assert viewer.main() == 0 and opened  # none: the start menu (cancelled)
