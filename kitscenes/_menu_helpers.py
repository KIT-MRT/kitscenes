from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol

from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings

from kitscenes._download_helper import (
    Hub,
    VersionConflict,
    _area_index,
    _gb,
    _manifest,
    archives,
)
from kitscenes._menu_constants import (
    ANSI_CLEAR_SCREEN,
    DEFAULT_JOBS,
    MENU_TEXT,
    MENU_VALUES,
    MODALITY_MODE_CHOICES,
    SCENE_SPLITS,
)

if TYPE_CHECKING:
    from kitscenes.download_menu import DownloadOptions


class MenuContext(Protocol):
    options: DownloadOptions
    repo_id: str
    hub: Hub
    manifest: Any
    area_index: Any


def load_manifest(menu: MenuContext, root_path: Path) -> None:
    try:
        with tempfile.TemporaryDirectory(prefix=MENU_TEXT["temp_prefix"]) as workdir:
            wdir = Path(workdir)
            menu.manifest = _manifest(root_path, menu.repo_id, hub=menu.hub, workdir=wdir)
            if archives.needs_area_index(
                menu.manifest.files,
                aerial_tiles=True,
                aerial_features=False,
                splits=None,
                scene_ids=None,
                cities=None,
                lidar=None,
                max_gb=None,
                where=[],
            ):
                menu.area_index = _area_index(root_path, menu.manifest, menu.hub, None, wdir)
    except (VersionConflict, OSError, ValueError) as err:
        print(MENU_TEXT["error_size"].format(err=err))
        menu.manifest = None
        menu.area_index = None


def _ensure_area_index(
    menu: MenuContext,
    aerial: dict[str, Any],
    selection: dict[str, Any],
) -> None:
    """Load the area index when the current selection needs it."""
    if menu.manifest is None or menu.area_index is not None:
        return
    if not archives.needs_area_index(menu.manifest.files, **aerial, **selection):
        return
    if not menu.options.root:
        return
    try:
        with tempfile.TemporaryDirectory(prefix=MENU_TEXT["temp_prefix"]) as workdir:
            menu.area_index = _area_index(
                Path(menu.options.root),
                menu.manifest,
                menu.hub,
                None,
                Path(workdir),
            )
    except (OSError, ValueError):
        menu.area_index = None


def estimate_selection(
    menu: MenuContext,
    options: Optional[DownloadOptions] = None,
) -> Optional[tuple[float, int]]:
    """Estimate download size and selected scene count from options or a candidate."""
    if menu.manifest is None:
        return None
    options = options or menu.options
    where_criteria: dict[str, object] = {}
    try:
        from kitscenes.cli import where_criterion

        for criterion in options.where:
            column, value = where_criterion(criterion)
            if column in where_criteria:
                raise ValueError(
                    f"--where {column} is given twice; list the values in one: {column}=a,b"
                )
            where_criteria[column] = value
    except (ImportError, argparse.ArgumentTypeError, ValueError):
        return None
    selection = dict(
        splits=options.splits or None,
        scene_ids=options.scenes or None,
        cities=options.cities or None,
        lidar=options.lidar,
        max_gb=options.max_gb,
        where=where_criteria or None,
    )
    filtered = archives.scene_filtered(**selection)
    aerial = {
        "aerial_tiles": not options.no_aerial,
        "aerial_features": (
            not options.no_aerial
            and not options.no_aerial_features
            and (options.aerial_features or not filtered)
        ),
    }
    _ensure_area_index(menu, aerial, selection)
    try:
        files = archives.select_files(
            menu.manifest.files,
            components=options.modalities or None,
            area_index=menu.area_index,
            **selection,
            **aerial,
        )
    except ValueError:
        return None
    scenes = {(file.split, file.scene_id) for file in files if file.scene_id}
    return float(_gb(files)), len(scenes)


def available_splits(menu: MenuContext) -> tuple[str, ...]:
    """The splits of the manifest (SCENE_SPLITS first, in that order, then the others sorted), else SCENE_SPLITS."""
    if menu.manifest is None:
        return SCENE_SPLITS
    present = {f.split for f in menu.manifest.files if getattr(f, "split", None)}
    return tuple(s for s in SCENE_SPLITS if s in present) + tuple(sorted(present - set(SCENE_SPLITS)))


def aerial_summary(options: DownloadOptions) -> str:
    if options.no_aerial:
        return MENU_VALUES["aerial_none_title"]
    if options.no_aerial_features:
        return MENU_VALUES["aerial_no_features_title"]
    if options.aerial_features:
        return MENU_VALUES["aerial_all_title"]
    return MENU_VALUES["aerial_default_title"]


def estimate_suffix(estimate: Optional[tuple[float, int]]) -> str:
    if estimate is None:
        return ""
    gb, scenes = estimate
    return f" [~ {gb:.1f} GB / {scenes} scenes]"


def clear_screen() -> None:
    if not sys.stdout.isatty():
        return
    sys.stdout.write(ANSI_CLEAR_SCREEN)
    sys.stdout.flush()


def breadcrumb_title(menu: MenuContext, step: int) -> str:
    labels = (
        MENU_TEXT["breadcrumb_scene"],
        MENU_TEXT["breadcrumb_customization"],
        MENU_TEXT["breadcrumb_download"],
    )
    breadcrumb = MENU_TEXT["breadcrumb_separator"].join(
        f"[{number}] {label.upper() if number == step else label}"
        for number, label in enumerate(labels[:step], start=1)
    )
    estimate = estimate_selection(menu)
    estimate_text = (
        f"{estimate[0]:.1f} GB / {estimate[1]} scenes"
        if estimate is not None
        else "unavailable"
    )
    return breadcrumb + MENU_TEXT["breadcrumb_estimate"].format(estimate=estimate_text)


def build_overview(menu: MenuContext) -> str:
    options = menu.options
    has_selections = any((
        options.root,
        options.splits,
        options.scenes,
        options.cities,
        options.lidar,
        options.where,
        options.modalities,
        options.max_gb is not None,
        options.dry_run,
        options.images is not None,
        options.jobs != DEFAULT_JOBS,
        options.aerial_features,
        options.no_aerial_features,
        options.no_aerial,
    ))
    if not has_selections:
        return MENU_TEXT["overview_no_selections"]

    assignment = MENU_TEXT["overview_assignment"]
    section_separator = MENU_TEXT["overview_section_separator"]
    indent = MENU_TEXT["overview_indent"]

    def entry(key: str, value: str) -> str:
        return f"{MENU_TEXT[f'overview_{key}']}{assignment}{value}"

    scene_values = []
    if options.root:
        scene_values.append(entry("root", options.root))
    if options.splits:
        scene_values.append(entry("splits", ", ".join(options.splits)))
    if options.scenes:
        scene_values.append(entry("scenes", ", ".join(options.scenes)))
    elif not options.splits:
        scene_values.append(entry("scenes", MENU_TEXT["overview_all"]))
    scene_values.append(entry(
        "cities",
        ", ".join(options.cities) if options.cities else MENU_TEXT["overview_all"],
    ))

    aerial = aerial_summary(options)

    if options.modalities in ((), ("all",)):
        modalities = MODALITY_MODE_CHOICES[0]
    elif options.modalities == ("none",):
        modalities = MODALITY_MODE_CHOICES[1]
    else:
        modalities = ", ".join(options.modalities)

    customization_values = (
        entry("lidar_type", options.lidar or MENU_TEXT["overview_lidar_default"]),
        entry("attributes", "; ".join(options.where) if options.where else MENU_TEXT["overview_all"]),
        entry("modalities", modalities),
        entry("aerial_data", aerial),
    )
    max_gb = (
        f"{options.max_gb:g} GB"
        if options.max_gb is not None
        else MENU_TEXT["overview_no_limit"]
    )
    download_values = (
        entry("max_gb", max_gb),
        entry("images", options.images or MENU_TEXT["images_default"]),
        entry("jobs", str(options.jobs)),
        entry(
            "dry_run",
            MENU_TEXT["overview_enabled"] if options.dry_run else MENU_TEXT["overview_disabled"],
        ),
    )
    sections = (
        (MENU_TEXT["overview_selection_section"], scene_values),
        (MENU_TEXT["overview_customization_section"], customization_values),
        (MENU_TEXT["overview_download_section"], download_values),
    )
    overview_lines = []
    for section, values in sections:
        overview_lines.append(f"{section}{section_separator}")
        overview_lines.extend(f"{indent}{value}" for value in values)
    return "\n".join(overview_lines)


def menu_prompt_title(
    menu: MenuContext,
    step: int,
    selection_title: str,
    notice: Optional[str] = None,
    show_navigation_hint: bool = True,
) -> str:
    clear_screen()
    hint = MENU_TEXT["breadcrumb_keys"] if show_navigation_hint else ""
    if notice:
        hint = f"{hint} — {notice}" if hint else notice
    template = (
        MENU_TEXT["menu_prompt_template"]
        if show_navigation_hint or notice
        else MENU_TEXT["menu_prompt_template_no_navigation"]
    )
    return template.format(
        breadcrumb=breadcrumb_title(menu, step),
        keys=hint,
        overview_title=MENU_TEXT["overview_title"],
        overview=build_overview(menu),
        selection_title=selection_title,
        separator=MENU_TEXT["menu_separator"],
    )


def ask_navigable(prompt: Any, current_step: int) -> Any:
    bindings = KeyBindings()

    if current_step >= 1:
        @bindings.add("1")
        def jump_to_scene(event) -> None:
            event.app.exit(result=MENU_VALUES["jump_scene"])

    if current_step >= 2:
        @bindings.add("2")
        def jump_to_customization(event) -> None:
            event.app.exit(result=MENU_VALUES["jump_customization"])

    if current_step >= 3:
        @bindings.add("3")
        def jump_to_download(event) -> None:
            event.app.exit(result=MENU_VALUES["jump_download"])

    prompt.application.key_bindings = merge_key_bindings(
        [prompt.application.key_bindings, bindings]
    )
    result = prompt.ask()
    jump_targets = {
        MENU_VALUES["jump_scene"]: 1,
        MENU_VALUES["jump_customization"]: 2,
        MENU_VALUES["jump_download"]: 3,
    }
    if isinstance(result, str) and result in jump_targets:
        return jump_targets[result]
    return result
