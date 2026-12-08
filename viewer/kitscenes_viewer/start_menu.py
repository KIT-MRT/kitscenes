from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import questionary

ENV_ROOT = "KITSCENES_ROOT"

VIEWER_CITIES = ("karlsruhe", "frankfurt", "sindelfingen")
CITY_MAP_NAMES = {city: city.capitalize() for city in VIEWER_CITIES}
AGGREGATE_CHOICES = ("auto", "geometry", "colour", "all")
DEFAULT_PORT = 8765
DEFAULT_DATA_PORT = 8767
DEFAULT_AGGREGATE_ATTRIBUTES = "auto"
ANSI_CLEAR_SCREEN = "\033[2J\033[H"

MENU_TEXT = {
    "root_env_set": "$KITSCENES_ROOT is set: {path}",
    "root_env_not_set": "$KITSCENES_ROOT not set.",
    "root_use_env": "Use this dataset",
    "root_use_other": "Choose a different dataset",
    "root_path": "Dataset folder:",
    "root_empty": "The dataset folder cannot be empty.",
    "start_by": "How should the viewer start?",
    "scene_id": "Enter the scene ID:",
    "scene_id_hint": "(look into {path}/data/<split>/<scene_id> for available scene IDs)",
    "city": "Select a city:",
    "action": "Continue:",
    "viewer_options": "Configure viewer options:",
    "finish": "Finish",
    "cache_dir": "Cache folder (empty = default):",
    "no_cache": "Disable caching?",
    "aggregate_attributes": "Whole-scene point attributes:",
    "build_aggregates": "Build cached whole-scene data and exit?",
    "port": "Viewer port (empty = default):",
    "data_port": "Scene data port (empty = default):",
    "no_browser": "Do not open a browser tab?",
    "tile_proxy_host": "Tile proxy host (empty = unset):",
    "port_invalid": "Enter a port between 1 and 65535.",
    "port_invalid_number": "Invalid number; the previous value was kept.",
    "unset": "unset",
    "default": "default",
    "enabled": "enabled",
    "disabled": "disabled",
    "generated": "Generated command: kitscenes-viewer ",
    "configure_options": "Configure viewer options",
    "start_viewer": "Start the viewer",
    "cache_summary": "Cache folder ({value})",
    "no_cache_summary": "Disable caching ({value})",
    "aggregate_summary": "Point attributes ({value})",
    "build_aggregates_summary": "Build scene caches ({value})",
    "port_summary": "Viewer port ({value})",
    "data_port_summary": "Scene data port ({value})",
    "no_browser_summary": "Browser opening ({value})",
    "tile_proxy_summary": "Tile proxy ({value})",
}

MENU_VALUES = {
    "scene_id": "scene_id",
    "city": "city",
    "options": "options",
    "start": "start",
    "finish": "finish",
    "cache_dir": "cache_dir",
    "no_cache": "no_cache",
    "aggregate_attributes": "aggregate_attributes",
    "build_aggregates": "build_aggregates",
    "port": "port",
    "data_port": "data_port",
    "no_browser": "no_browser",
    "tile_proxy_host": "tile_proxy_host",
    "start_by_scene_id": "Start from a single scene",
    "start_by_city": "Start a whole city",
    "use_env": "Use this path",
    "use_other": "Use a different path",
    "city_name": "--city-name",
    "map": "--map",
    "cache_dir_flag": "--cache-dir",
    "no_cache_flag": "--no-cache",
    "aggregate_attributes_flag": "--aggregate-attributes",
    "build_aggregates_flag": "--build-aggregates",
    "port_flag": "--port",
    "data_port_flag": "--data-port",
    "no_browser_flag": "--no-browser",
    "tile_proxy_host_flag": "--tile-proxy-host",
}


def clear_screen() -> None:
    if not sys.stdout.isatty():
        return
    sys.stdout.write(ANSI_CLEAR_SCREEN)
    sys.stdout.flush()


@dataclass
class ViewerOptions:
    """Typed state for the viewer menu."""

    path: Optional[str] = None
    start_by: Optional[str] = None  # "scene_id" | "city" | None
    scene_id: Optional[str] = None
    city_name: Optional[str] = None
    map_path: Optional[str] = None
    cache_dir: Optional[str] = None
    no_cache: bool = False
    aggregate_attributes: Optional[str] = DEFAULT_AGGREGATE_ATTRIBUTES
    build_aggregates: bool = False
    port: Optional[int] = DEFAULT_PORT
    data_port: Optional[int] = DEFAULT_DATA_PORT
    no_browser: bool = False
    tile_proxy_host: Optional[str] = None

    def resolve_scene_path(self) -> Optional[Path]:
        if not self.scene_id:
            return None

        if self.path:
            selected = Path(self.path).expanduser()
            if selected.name == self.scene_id and (selected / "poses.txt").is_file():
                return selected

        root = Path(self.path).expanduser() if self.path else None
        if root is None:
            env_root = os.environ.get(ENV_ROOT, "").strip()
            root = Path(env_root).expanduser() if env_root else None
        if root is None:
            return None

        data_root = root / "data"
        if not data_root.is_dir():
            return None
        matches = sorted(
            candidate
            for split in data_root.iterdir()
            if split.is_dir()
            for candidate in (split / self.scene_id,)
            if candidate.is_dir() and (candidate / "poses.txt").is_file()
        )
        return matches[0] if matches else None

    def to_argv(self) -> list[str]:
        argv: list[str] = []
        if self.start_by == "scene_id" and self.scene_id:
            scene_path = self.resolve_scene_path()
            if scene_path is not None:
                argv.append(str(scene_path))
            elif self.path:
                argv.append(str(Path(self.path).expanduser()))
        elif self.path:
            argv.append(self.path)
        if self.start_by == "city" and self.city_name:
            argv += [MENU_VALUES["city_name"], self.city_name]
        if self.map_path:
            argv += [MENU_VALUES["map"], self.map_path]
        if self.cache_dir:
            argv += [MENU_VALUES["cache_dir_flag"], self.cache_dir]
        if self.no_cache:
            argv.append(MENU_VALUES["no_cache_flag"])
        if self.aggregate_attributes:
            argv += [MENU_VALUES["aggregate_attributes_flag"], self.aggregate_attributes]
        if self.build_aggregates:
            argv.append(MENU_VALUES["build_aggregates_flag"])
        if self.port is not None:
            argv += [MENU_VALUES["port_flag"], str(self.port)]
        if self.data_port is not None:
            argv += [MENU_VALUES["data_port_flag"], str(self.data_port)]
        if self.no_browser:
            argv.append(MENU_VALUES["no_browser_flag"])
        if self.tile_proxy_host:
            argv += [MENU_VALUES["tile_proxy_host_flag"], self.tile_proxy_host]
        return argv


class StartMenu:
    """Interactive menu for launching kitscenes-viewer."""

    def __init__(self) -> None:
        self.options = ViewerOptions()

    @property
    def argv(self) -> list[str]:
        return self.options.to_argv()

    def ask_root(self) -> bool:
        raw_env = os.environ.get(ENV_ROOT, "").strip()
        if raw_env:
            env_path = str(Path(raw_env).expanduser())
            clear_screen()
            choice = questionary.select(
                MENU_TEXT["root_env_set"].format(path=env_path),
                choices=[
                    MENU_VALUES["use_env"],
                    MENU_VALUES["use_other"],
                ],
            ).ask()
            if choice is None:
                return False
            if choice == MENU_VALUES["use_env"]:
                self.options.path = env_path
                return True
        else:
            print(MENU_TEXT["root_env_not_set"])

        if raw_env:
            clear_screen()
        entered = questionary.text(MENU_TEXT["root_path"], default="").ask()
        if entered is None or not entered.strip():
            if entered is not None:
                print(MENU_TEXT["root_empty"])
            return False

        self.options.path = str(Path(entered.strip()).expanduser())
        return True

    def ask_start_by(self) -> bool:
        clear_screen()
        mode = questionary.select(
            MENU_TEXT["start_by"],
            choices=[
                questionary.Choice(title=MENU_VALUES["start_by_scene_id"], value=MENU_VALUES["scene_id"]),
                questionary.Choice(title=MENU_VALUES["start_by_city"], value=MENU_VALUES["city"]),
            ],
        ).ask()
        if mode is None:
            return False

        self.options.start_by = mode

        if mode == MENU_VALUES["scene_id"]:
            clear_screen()
            raw_scene = questionary.text(
                MENU_TEXT["scene_id"],
                default=self.options.scene_id or "",
                instruction="\n" + MENU_TEXT["scene_id_hint"].format(path=self.options.path) + "\n",
            ).ask()
            if raw_scene is None:
                return False
            cleaned = raw_scene.strip()
            self.options.scene_id = cleaned or None
            self.options.city_name = None
            self.options.map_path = None
            if self.options.scene_id:
                scene_path = self.options.resolve_scene_path()
                if scene_path is not None:
                    self.options.path = str(scene_path)
            return True

        clear_screen()
        from .scene.cache import default_cache_dir
        from .scene.city import CityIndex

        city_counts = CityIndex(
            self.options.path,
            cache_dir=default_cache_dir(),
        ).counts()
        picked_city = questionary.select(
            MENU_TEXT["city"],
            choices=[
                questionary.Choice(
                    title=(
                        f"{CITY_MAP_NAMES[city]} ({city_counts.get(city, 0)} "
                        f"{'scene' if city_counts.get(city, 0) == 1 else 'scenes'})"
                    ),
                    value=city,
                )
                for city in VIEWER_CITIES
            ],
            default=self.options.city_name if self.options.city_name in VIEWER_CITIES else VIEWER_CITIES[0],
        ).ask()
        if picked_city is None:
            return False
        self.options.city_name = picked_city.lower()
        map_name = CITY_MAP_NAMES[picked_city]
        self.options.map_path = str(Path(self.options.path) / "lanelet2_hd_maps" / f"{map_name}.osm")
        self.options.scene_id = None
        return True

    def ask_options(self) -> bool:
        expanded: set[str] = set()
        default_choice = "toggle:cache_dir"
        notice: Optional[str] = None
        while True:
            summary_cache = self.options.cache_dir or MENU_TEXT["default"]
            summary_no_cache = MENU_TEXT["enabled"] if self.options.no_cache else MENU_TEXT["disabled"]
            summary_agg = self.options.aggregate_attributes or MENU_TEXT["default"]
            summary_build_agg = MENU_TEXT["enabled"] if self.options.build_aggregates else MENU_TEXT["disabled"]
            summary_port = str(self.options.port) if self.options.port is not None else MENU_TEXT["default"]
            summary_data_port = str(self.options.data_port) if self.options.data_port is not None else MENU_TEXT["default"]
            summary_no_browser = MENU_TEXT["enabled"] if self.options.no_browser else MENU_TEXT["disabled"]
            summary_proxy = self.options.tile_proxy_host or MENU_TEXT["default"]

            sections = (
                ("cache_dir", MENU_TEXT["cache_summary"].format(value=summary_cache)),
                ("no_cache", MENU_TEXT["no_cache_summary"].format(value=summary_no_cache)),
                ("aggregate_attributes", MENU_TEXT["aggregate_summary"].format(value=summary_agg)),
                ("build_aggregates", MENU_TEXT["build_aggregates_summary"].format(value=summary_build_agg)),
                ("port", MENU_TEXT["port_summary"].format(value=summary_port)),
                ("data_port", MENU_TEXT["data_port_summary"].format(value=summary_data_port)),
                ("no_browser", MENU_TEXT["no_browser_summary"].format(value=summary_no_browser)),
                ("tile_proxy_host", MENU_TEXT["tile_proxy_summary"].format(value=summary_proxy)),
            )
            choices = []
            for key, summary in sections:
                indicator = "▼" if key in expanded else "▶"
                choices.append(questionary.Choice(
                    title=f"{indicator} {summary}",
                    value=f"toggle:{key}",
                ))
                if key not in expanded:
                    continue

                if key == "cache_dir":
                    choices.append(questionary.Choice(
                        title="  [edit] set cache folder",
                        value="cache_dir:edit",
                    ))
                elif key == "no_cache":
                    choices.extend((
                        questionary.Choice(
                            title=f"  [{'x' if self.options.no_cache else ' '}] enabled",
                            value="no_cache:enabled",
                        ),
                        questionary.Choice(
                            title=f"  [{' ' if self.options.no_cache else 'x'}] disabled",
                            value="no_cache:disabled",
                        ),
                    ))
                elif key == "aggregate_attributes":
                    for value in (MENU_TEXT["unset"], *AGGREGATE_CHOICES):
                        active_value = self.options.aggregate_attributes or MENU_TEXT["unset"]
                        choices.append(questionary.Choice(
                            title=f"  [{'x' if value == active_value else ' '}] {value}",
                            value=f"aggregate_attributes:{value}",
                        ))
                elif key == "build_aggregates":
                    choices.extend((
                        questionary.Choice(
                            title=f"  [{'x' if self.options.build_aggregates else ' '}] enabled",
                            value="build_aggregates:enabled",
                        ),
                        questionary.Choice(
                            title=f"  [{' ' if self.options.build_aggregates else 'x'}] disabled",
                            value="build_aggregates:disabled",
                        ),
                    ))
                elif key == "port":
                    choices.append(questionary.Choice(
                        title="  [edit] set viewer port",
                        value="port:edit",
                    ))
                elif key == "data_port":
                    choices.append(questionary.Choice(
                        title="  [edit] set scene data port",
                        value="data_port:edit",
                    ))
                elif key == "no_browser":
                    choices.extend((
                        questionary.Choice(
                            title=f"  [{'x' if self.options.no_browser else ' '}] enabled",
                            value="no_browser:enabled",
                        ),
                        questionary.Choice(
                            title=f"  [{' ' if self.options.no_browser else 'x'}] disabled",
                            value="no_browser:disabled",
                        ),
                    ))
                elif key == "tile_proxy_host":
                    choices.append(questionary.Choice(
                        title="  [edit] set tile proxy host",
                        value="tile_proxy_host:edit",
                    ))

            choices.append(questionary.Choice(
                title=MENU_TEXT["finish"],
                value=MENU_VALUES["finish"],
            ))
            prompt_title = MENU_TEXT["viewer_options"]
            if notice:
                prompt_title = f"{prompt_title}\n{notice}"
                notice = None
            clear_screen()
            choice = questionary.select(
                prompt_title,
                choices=choices,
                default=default_choice,
            ).ask()

            if choice is None:
                return False
            if choice == MENU_VALUES["finish"]:
                return True
            if choice.startswith("toggle:"):
                key = choice.split(":", 1)[1]
                if key in expanded:
                    expanded.remove(key)
                else:
                    expanded.add(key)
                default_choice = choice
                continue

            if choice == "cache_dir:edit":
                clear_screen()
                val = questionary.text(MENU_TEXT["cache_dir"], default=self.options.cache_dir or "").ask()
                if val is not None:
                    self.options.cache_dir = val.strip() or None

            elif choice.startswith("no_cache:"):
                self.options.no_cache = choice == "no_cache:enabled"

            elif choice.startswith("aggregate_attributes:"):
                value = choice.split(":", 1)[1]
                self.options.aggregate_attributes = None if value == MENU_TEXT["unset"] else value

            elif choice.startswith("build_aggregates:"):
                self.options.build_aggregates = choice == "build_aggregates:enabled"

            elif choice == "port:edit":
                clear_screen()
                raw = questionary.text(MENU_TEXT["port"], default="" if self.options.port is None else str(self.options.port)).ask()
                if raw is not None:
                    cleaned = raw.strip()
                    if not cleaned:
                        self.options.port = None
                    else:
                        try:
                            port_val = int(cleaned)
                            if 1 <= port_val <= 65535:
                                self.options.port = port_val
                            else:
                                notice = MENU_TEXT["port_invalid"]
                        except ValueError:
                            notice = MENU_TEXT["port_invalid_number"]

            elif choice == "data_port:edit":
                clear_screen()
                raw = questionary.text(MENU_TEXT["data_port"], default="" if self.options.data_port is None else str(self.options.data_port)).ask()
                if raw is not None:
                    cleaned = raw.strip()
                    if not cleaned:
                        self.options.data_port = None
                    else:
                        try:
                            port_val = int(cleaned)
                            if 1 <= port_val <= 65535:
                                self.options.data_port = port_val
                            else:
                                notice = MENU_TEXT["port_invalid"]
                        except ValueError:
                            notice = MENU_TEXT["port_invalid_number"]

            elif choice.startswith("no_browser:"):
                self.options.no_browser = choice == "no_browser:enabled"

            elif choice == "tile_proxy_host:edit":
                clear_screen()
                val = questionary.text(
                    MENU_TEXT["tile_proxy_host"],
                    default=self.options.tile_proxy_host or "",
                ).ask()
                if val is not None:
                    self.options.tile_proxy_host = val.strip() or None

            default_choice = choice

    def run(self) -> Optional[list[str]]:
        if not self.ask_root():
            return None
        if not self.ask_start_by():
            return None

        while True:
            clear_screen()
            action = questionary.select(
                MENU_TEXT["action"],
                choices=[
                    questionary.Choice(title=MENU_TEXT["configure_options"], value=MENU_VALUES["options"]),
                    questionary.Choice(title=MENU_TEXT["start_viewer"], value=MENU_VALUES["start"]),
                ],
            ).ask()
            if action is None:
                return None
            if action == MENU_VALUES["options"]:
                if not self.ask_options():
                    return None
            elif action == MENU_VALUES["start"]:
                argv = self.argv
                print(MENU_TEXT["generated"] + shlex.join(argv))
                return argv