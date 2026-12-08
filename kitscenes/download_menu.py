from pathlib import Path
import shlex
import questionary
import os
from dataclasses import dataclass, replace
from typing import Optional

from kitscenes._download_helper import Hub
from kitscenes._menu_constants import (
    CITIES,
    COMMAND_OUTPUT,
    DEFAULT_JOBS,
    ENV_ROOT,
    FINISH_LABEL,
    IMAGE_CHOICES,
    LIDAR_CHOICES,
    MENU_TEXT,
    MENU_VALUES,
    MODALITY_CHOICES,
    MODALITY_ITEMS,
    MODALITY_MODE_CHOICES,
    SCENE_EXAMPLE_CITY_IDS,
)
from kitscenes._menu_helpers import (
    aerial_summary,
    ask_navigable,
    available_splits,
    clear_screen,
    estimate_selection,
    estimate_suffix,
    load_manifest,
    menu_prompt_title,
)


@dataclass
class DownloadOptions:
    """Typed state for the download menu; the defaults are the CLI's (no flag given)."""

    root: Optional[str] = None
    splits: tuple[str, ...] = ()
    scenes: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()
    lidar: Optional[str] = None
    where: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    max_gb: Optional[float] = None
    dry_run: bool = False
    images: Optional[str] = None  # None: no --images (the release's images, or the root's recipe)
    jobs: int = DEFAULT_JOBS
    # None of the three: the CLI's rule (the DINOv3 features with a full download, not with a filtered one).
    aerial_features: bool = False
    no_aerial_features: bool = False
    no_aerial: bool = False

    def to_argv(self) -> list[str]:
        argv = [MENU_VALUES["download"]]
        if self.root:
            argv.append(self.root)
        if self.splits:
            argv += [MENU_VALUES["splits"], *self.splits]
        if self.scenes:
            argv += [MENU_VALUES["scenes"], *self.scenes]
        if self.cities:
            argv += [MENU_VALUES["cities"], *self.cities]
        if self.lidar:
            argv += [MENU_VALUES["lidar"], self.lidar]
        for criterion in self.where:
            argv += [MENU_VALUES["where"], criterion]
        if self.modalities:
            argv += [MENU_VALUES["modalities"], *self.modalities]
        if self.max_gb is not None:
            argv += [MENU_VALUES["max_gb"], str(self.max_gb)]
        if self.dry_run:
            argv.append(MENU_VALUES["dry_run"])
        if self.images:
            argv += [MENU_VALUES["images"], self.images]
        if self.jobs != DEFAULT_JOBS:
            argv += [MENU_VALUES["jobs"], str(self.jobs)]

        if self.no_aerial:
            argv.append("--no-aerial")
        elif self.no_aerial_features:
            argv.append("--no-aerial-features")
        elif self.aerial_features:
            argv.append("--aerial-features")
        return argv


class DownloadMenu:
    """Interactive download menu with typed state and final argv output."""

    def __init__(self, repo_id: str,*, hub: Optional[Hub] = None) -> None:
        self.options = DownloadOptions()
        self.repo_id = repo_id
        self.hub = hub or Hub(repo_id)
        self.manifest = None
        self.area_index = None

    @property
    def argv(self) -> list[str]:
        """Return the CLI-compatible argv representation for compatibility."""
        return self.options.to_argv()

    def ask_root(self) -> bool:
        raw_env = os.environ.get(ENV_ROOT, "").strip()
        if raw_env:
            env_path = str(Path(raw_env).expanduser())
            clear_screen()
            choice = questionary.select(
                MENU_TEXT["root_env_set"].format(path=env_path),
                choices=[MENU_VALUES["root_use_env"], MENU_VALUES["root_use_other"]],
            ).ask()
            if choice is None:
                return False
            if choice == MENU_VALUES["root_use_env"]:
                self.options.root = env_path
                return True
        else:
            print(MENU_TEXT["root_env_not_set"])

        clear_screen()
        entered = questionary.text(MENU_TEXT["root_path"], default="").ask()
        if entered is None or not entered.strip():
            if entered is not None:
                print(MENU_TEXT["root_empty"])
            return False

        root_str = str(Path(entered.strip()).expanduser())
        self.options.root = root_str
        return True

    def ask_scene_selection(self) -> Optional[int]:
        none_options = replace(self.options, splits=(), scenes=(), cities=())
        scene_estimate_note: Optional[str] = None

        default_mode = (
            MENU_VALUES["scene_ids"]
            if self.options.scenes
            else MENU_VALUES["scene_splits"]
        )
        mode = ask_navigable(questionary.select(
            menu_prompt_title(self, 1, MENU_TEXT["scene_filter"]),
            choices=[
                questionary.Choice(title=MENU_VALUES["scene_splits"], value=MENU_VALUES["scene_splits"]),
                questionary.Choice(title=MENU_VALUES["scene_ids"], value=MENU_VALUES["scene_ids"]),
                questionary.Choice(
                    title=f"{MENU_VALUES['scene_all']}{estimate_suffix(estimate_selection(self, none_options))}",
                    value=MENU_VALUES["scene_all"],
                ),
                questionary.Choice(
                    title=MENU_TEXT["scene_quick_start"],
                    value=MENU_VALUES["scene_quick_start"],
                ),
            ],
            default=default_mode,
        ), current_step=1)
        if isinstance(mode, int):
            return mode
        if mode is None:
            return None

        if mode == MENU_VALUES["scene_quick_start"]:
            example_scenes = {
                MENU_VALUES["scene_example_id"]: (MENU_VALUES["scene_example_id"],),
                MENU_VALUES["scene_examples_each_city"]: SCENE_EXAMPLE_CITY_IDS,
            }
            one_scene_estimate = estimate_selection(
                self,
                replace(none_options, scenes=example_scenes[MENU_VALUES["scene_example_id"]]),
            )
            each_city_estimate = estimate_selection(
                self,
                replace(none_options, scenes=example_scenes[MENU_VALUES["scene_examples_each_city"]]),
            )
            quick_start = ask_navigable(questionary.select(
                menu_prompt_title(self, 1, MENU_TEXT["scene_quick_start"]),
                choices=[
                    questionary.Choice(
                        title=f"{MENU_TEXT['scene_example_one']}{estimate_suffix(one_scene_estimate)}",
                        value=MENU_VALUES["scene_example_id"],
                    ),
                    questionary.Choice(
                        title=f"{MENU_TEXT['scene_examples_each_city']}{estimate_suffix(each_city_estimate)}",
                        value=MENU_VALUES["scene_examples_each_city"],
                    ),
                ],
            ), current_step=1)
            if isinstance(quick_start, int):
                return quick_start
            if quick_start is None:
                return None
            self.options.splits = ()
            self.options.scenes = example_scenes[quick_start]
            self.options.cities = ()
            return 2

        if mode == MENU_VALUES["scene_splits"]:
            split_choices = []
            for split in available_splits(self):
                probe_options = replace(self.options, splits=(split,), scenes=(), cities=())
                split_choices.append(questionary.Choice(
                    title=f"{split}{estimate_suffix(estimate_selection(self, probe_options))}",
                    value=split,
                    checked=split in self.options.splits,
                ))
            picked = ask_navigable(questionary.checkbox(
                menu_prompt_title(self, 1, MENU_TEXT["scene_splits"]),
                choices=split_choices,
            ), current_step=1)
            if isinstance(picked, int):
                return picked
            if picked is None:
                return None
            self.options.scenes = ()
            self.options.splits = tuple(picked)
        elif mode == MENU_VALUES["scene_ids"]:
            raw = questionary.text(
                menu_prompt_title(
                    self,
                    1,
                    MENU_TEXT["scene_ids"],
                    show_navigation_hint=False,
                ),
                default=" ".join(self.options.scenes),
            ).ask()
            if raw is None:
                return None
            tokens = [
                p.strip()
                for p in raw.replace(",", " ").split()
                if p.strip()
            ]
            self.options.splits = ()
            self.options.scenes = tuple(tokens)
            if tokens:
                scene_estimate = estimate_suffix(estimate_selection(self, self.options))
                if scene_estimate:
                    scene_estimate_note = f"{MENU_TEXT['download_estimated']} {scene_estimate.strip()}"
        else:
            self.options.splits = ()
            self.options.scenes = ()

        all_cities_selected = (
            not self.options.cities
            or set(self.options.cities) == set(CITIES)
        )
        all_cities_options = replace(self.options, cities=())  # no city filter: "all" is not a filtered download
        city_choices = [
            questionary.Choice(
                title=f"all{estimate_suffix(estimate_selection(self, all_cities_options))}",
                value=MENU_VALUES["cities_all"],
                checked=all_cities_selected,
            )
        ]
        for city in CITIES:
            probe_options = replace(self.options, cities=(city,))
            city_choices.append(questionary.Choice(
                title=f"{city}{estimate_suffix(estimate_selection(self, probe_options))}",
                value=city,
                checked=not all_cities_selected and city in self.options.cities,
            ))
        cities = ask_navigable(questionary.checkbox(
            menu_prompt_title(self, 1, MENU_TEXT["scene_cities"], scene_estimate_note),
            choices=city_choices,
        ), current_step=1)
        if isinstance(cities, int):
            return cities
        if cities is None:
            return None
        if MENU_VALUES["cities_all"] in cities or set(cities) >= set(CITIES):
            self.options.cities = ()
        else:
            self.options.cities = tuple(city for city in CITIES if city in cities)
        return 2

    def ask_customization_selection(self) -> Optional[int]:
        expanded: set[str] = set()
        default_choice = "toggle:modality"
        while True:
            summary_lidar_type = self.options.lidar or "velodyne + hesai"
            summary_where = ", ".join(self.options.where) if self.options.where else "no filters"
            if self.options.modalities in ((), ("all",)):
                summary_modalities = MODALITY_MODE_CHOICES[0]
            elif self.options.modalities == ("none",):
                summary_modalities = MODALITY_MODE_CHOICES[1]
            else:
                summary_modalities = ", ".join(self.options.modalities)

            choices = []
            # key, label, summary
            sections = (
                ("modality", "modalities", summary_modalities),
                ("aerial", "aerial data", aerial_summary(self.options)),
                ("lidar_type", "lidar type", summary_lidar_type),
                ("where", "by attributes", summary_where),
            )
            for key, label, summary in sections:
                indicator = "▼" if key in expanded else "▶"
                choices.append(questionary.Choice(
                    title=f"{indicator} {label} (selected: {summary})",
                    value=f"toggle:{key}",
                ))

                if key not in expanded:
                    continue

                if key == "lidar_type":
                    for opt in LIDAR_CHOICES:
                        val = None if opt == "velodyne and hesai" else opt
                        active = (val is None and self.options.lidar is None) or val == self.options.lidar
                        marker = "[x]" if active else "[ ]"
                        probe_options = replace(self.options, lidar=val)
                        choices.append(questionary.Choice(
                            title=f"  {marker} {opt}{estimate_suffix(estimate_selection(self, probe_options))}",
                            value=f"lidar_type:{opt}",
                        ))
                elif key == "where":
                    choices.extend((
                        questionary.Separator(MENU_TEXT["customization_where_help"]),
                        questionary.Separator(MENU_TEXT["customization_where_path"]),
                        questionary.Separator(MENU_TEXT["customization_where_example"]),
                    ))
                    choices.append(questionary.Choice(
                        title="  [edit] edit attributes",
                        value="where:edit",
                    ))
                elif key == "modality":
                    for mode in MODALITY_MODE_CHOICES:
                        if mode == MODALITY_MODE_CHOICES[0]:
                            active = self.options.modalities in ((), ("all",))
                            probe_options = replace(self.options, modalities=("all",))
                        elif mode == MODALITY_MODE_CHOICES[1]:
                            active = self.options.modalities == ("none",)
                            probe_options = replace(self.options, modalities=("none",))
                        else:
                            active = self.options.modalities not in ((), ("all",), ("none",))
                            probe_options = None
                        marker = "[x]" if active else "[ ]"
                        if mode == MODALITY_MODE_CHOICES[2]:
                            indicator = "▼" if "modality_custom" in expanded else "▶"
                            choices.append(questionary.Choice(
                                title=f"  {indicator} {marker} {mode}",
                                value="toggle:modality_custom",
                            ))
                        else:
                            suffix = "" if probe_options is None else estimate_suffix(estimate_selection(self, probe_options))
                            choices.append(questionary.Choice(
                                title=f"  {marker} {mode}{suffix}",
                                value=f"modality_mode:{mode}",
                            ))
                    if "modality_custom" in expanded:
                        if self.options.modalities in ((), ("all",)):
                            selected_modalities = set(MODALITY_ITEMS)
                        elif self.options.modalities == ("none",):
                            selected_modalities = set()
                        else:
                            selected_modalities = set(self.options.modalities)
                        for modality in MODALITY_CHOICES:
                            active = modality in selected_modalities
                            marker = "[x]" if active else "[ ]"
                            probe_options = replace(
                                self.options,
                                modalities=(modality,),
                            )
                            choices.append(questionary.Choice(
                                title=f"    {marker} {modality}{estimate_suffix(estimate_selection(self, probe_options))}",
                                value=f"modality:{modality}",
                            ))
                elif key == "aerial":
                    aerial_choices = (
                        ("default", MENU_VALUES["aerial_default"], MENU_VALUES["aerial_default_title"]),
                        ("all", MENU_VALUES["aerial_all"], MENU_VALUES["aerial_all_title"]),
                        ("no_features", MENU_VALUES["aerial_no_features"], MENU_VALUES["aerial_no_features_title"]),
                        ("none", MENU_VALUES["aerial_none"], MENU_VALUES["aerial_none_title"]),
                    )
                    for _, val, title in aerial_choices:
                        is_default = not (self.options.aerial_features or self.options.no_aerial_features
                                          or self.options.no_aerial)
                        active = (
                            (val == MENU_VALUES["aerial_default"] and is_default)
                            or (val == MENU_VALUES["aerial_all"] and self.options.aerial_features)
                            or (val == MENU_VALUES["aerial_no_features"] and self.options.no_aerial_features)
                            or (val == MENU_VALUES["aerial_none"] and self.options.no_aerial)
                        )
                        marker = "[x]" if active else "[ ]"
                        probe_options = replace(
                            self.options,
                            aerial_features=(val == MENU_VALUES["aerial_all"]),
                            no_aerial_features=(val == MENU_VALUES["aerial_no_features"]),
                            no_aerial=(val == MENU_VALUES["aerial_none"]),
                        )
                        choices.append(questionary.Choice(
                            title=f"  {marker} {title}{estimate_suffix(estimate_selection(self, probe_options))}",
                            value=f"aerial:{val}",
                        ))

            choices.append(questionary.Choice(title=FINISH_LABEL, value=MENU_VALUES["finish"]))
            choice = ask_navigable(questionary.select(
                menu_prompt_title(self, 2, MENU_TEXT["customization_title"]),
                choices=choices,
                default=default_choice,
            ), current_step=2)
            if isinstance(choice, int):
                return choice
            if choice is None:
                return None
            if choice == MENU_VALUES["finish"]:
                return 3
            if choice.startswith("toggle:"):
                key = choice.split(":", 1)[1]
                if key in expanded:
                    expanded.remove(key)
                    if key == "modality":
                        expanded.discard("modality_custom")
                else:
                    expanded.add(key)
                    if key == "modality_custom":
                        expanded.add("modality")
                default_choice = choice
                continue

            if choice.startswith("lidar_type:"):
                opt = choice.split(":", 1)[1]
                self.options.lidar = None if opt == "velodyne and hesai" else opt
                default_choice = "toggle:lidar_type"
            elif choice == "where:edit":
                raw = questionary.text(menu_prompt_title(
                    self,
                    2,
                    MENU_TEXT["customization_where"],
                    show_navigation_hint=False,
                )).ask()
                if raw is None:
                    return None
                cleaned = raw.strip()
                parts = (
                    [p.strip() for p in cleaned.split(";") if p.strip()]
                    if cleaned
                    else []
                )
                if (
                    len(parts) == 1
                    and " " in parts[0]
                    and "=" in parts[0]
                ):
                    sp = parts[0].split()
                    if all("=" in x for x in sp):
                        parts = sp
                self.options.where = tuple(parts)
                default_choice = "toggle:where"
            elif choice.startswith("modality_mode:"):
                mode = choice.split(":", 1)[1]
                if mode in MODALITY_MODE_CHOICES[:2]:
                    self.options.modalities = (
                        ("all",)
                        if mode == MODALITY_MODE_CHOICES[0]
                        else ("none",)
                    )
                    default_choice = "toggle:modality"
            elif choice.startswith("modality:"):
                modality = choice.split(":", 1)[1]
                if self.options.modalities in ((), ("all",)):
                    current = set(MODALITY_ITEMS)
                elif self.options.modalities == ("none",):
                    current = set()
                else:
                    current = set(self.options.modalities)

                if modality in current:
                    current.remove(modality)
                else:
                    current.add(modality)

                self.options.modalities = tuple(
                    item for item in MODALITY_ITEMS if item in current
                )
                default_choice = choice
            elif choice.startswith("aerial:"):
                val = choice.split(":", 1)[1]
                self.options.aerial_features = val == MENU_VALUES["aerial_all"]
                self.options.no_aerial_features = val == MENU_VALUES["aerial_no_features"]
                self.options.no_aerial = val == MENU_VALUES["aerial_none"]
                default_choice = "toggle:aerial"

    def ask_download_settings(self) -> Optional[int]:
        expanded: set[str] = set()
        default_choice = "toggle:max_gb"
        notice: Optional[str] = None
        while True:
            summary_gb = (
                f"{self.options.max_gb:g} GB"
                if self.options.max_gb is not None
                else "no limit"
            )
            summary_dry = "enabled" if self.options.dry_run else "disabled"
            summary_img = self.options.images or MENU_TEXT["images_default"]
            summary_jobs = str(self.options.jobs)

            sections = (
                ("max_gb", MENU_TEXT["download_max_gb_section"], summary_gb),
                ("dry_run", MENU_TEXT["download_dry_run_section"], summary_dry),
                ("images", MENU_TEXT["download_images_section"], summary_img),
                ("jobs", MENU_TEXT["download_jobs_section"], summary_jobs),
            )
            choices = []
            for key, label, summary in sections:
                indicator = "▼" if key in expanded else "▶"
                choices.append(questionary.Choice(
                    title=f"{indicator} {label} (selected: {summary})",
                    value=f"toggle:{key}",
                ))
                if key not in expanded:
                    continue
                if key == "max_gb":
                    choices.append(questionary.Choice(title="  [edit] set size limit", value="max_gb:edit"))
                elif key == "dry_run":
                    choices.append(questionary.Choice(
                        title=f"  [{'x' if self.options.dry_run else ' '}] enabled",
                        value="dry_run:enabled",
                    ))
                    choices.append(questionary.Choice(
                        title=f"  [{'x' if not self.options.dry_run else ' '}] disabled",
                        value="dry_run:disabled",
                    ))
                elif key == "images":
                    for image in IMAGE_CHOICES:
                        active = (self.options.images or "default") == image
                        marker = "[x]" if active else "[ ]"
                        choices.append(questionary.Choice(
                            title=f"  {marker} {image}",
                            value=f"images:{image}",
                        ))
                elif key == "jobs":
                    choices.append(questionary.Choice(title="  [edit] set parallel download count", value="jobs:edit"))

            choices.append(questionary.Choice(title=FINISH_LABEL, value=FINISH_LABEL))
            title = menu_prompt_title(self, 3, MENU_TEXT["download_title"], notice)
            notice = None
            choice = ask_navigable(questionary.select(
                title,
                choices=choices,
                default=default_choice,
                instruction="(Use arrow keys)\nFor more advanced settings use CLI",
            ), current_step=3)
            if isinstance(choice, int):
                return choice
            if choice is None:
                return None
            if choice == FINISH_LABEL:
                return 4
            if choice.startswith("toggle:"):
                key = choice.split(":", 1)[1]
                if key in expanded:
                    expanded.remove(key)
                else:
                    expanded.add(key)
                default_choice = choice
                continue

            if choice == "max_gb:edit":
                raw = questionary.text(
                    menu_prompt_title(
                        self,
                        3,
                        MENU_TEXT["download_max_gb"],
                        show_navigation_hint=False,
                    ),
                    default="" if self.options.max_gb is None else str(self.options.max_gb),
                ).ask()
                if raw is None:
                    return None
                cleaned = raw.strip().replace(",", ".")
                if cleaned == "":
                    self.options.max_gb = None
                else:
                    try:
                        val = float(cleaned)
                        if val > 0:
                            self.options.max_gb = val
                        else:
                            notice = MENU_TEXT["error_max_gb"]
                    except ValueError:
                        notice = MENU_TEXT["error_max_gb_invalid"]
                expanded.discard("max_gb")
                default_choice = "toggle:max_gb"
            elif choice.startswith("dry_run:"):
                self.options.dry_run = choice == "dry_run:enabled"
                default_choice = "toggle:dry_run"
            elif choice.startswith("images:"):
                image = choice.split(":", 1)[1]
                self.options.images = None if image == "default" else image
                default_choice = "toggle:images"
            elif choice == "jobs:edit":
                raw = questionary.text(
                    menu_prompt_title(
                        self,
                        3,
                        MENU_TEXT["download_jobs"],
                        show_navigation_hint=False,
                    ),
                    default=str(self.options.jobs),
                ).ask()
                if raw is None:
                    return None
                cleaned = raw.strip()
                if cleaned == "":
                    self.options.jobs = DEFAULT_JOBS
                else:
                    try:
                        val_jobs = int(cleaned)
                        if val_jobs >= 1:
                            self.options.jobs = val_jobs
                        else:
                            notice = MENU_TEXT["error_jobs"]
                    except ValueError:
                        notice = MENU_TEXT["error_jobs_invalid"]
                expanded.discard("jobs")
                default_choice = "toggle:jobs"

    def run(self) -> Optional[list[str]]:
        if not self.ask_root():
            return None
        if self.options.root is None:
            return None
        load_manifest(self, Path(self.options.root))
        step = 1
        while step <= 3:
            if step == 1:
                next_step = self.ask_scene_selection()
            elif step == 2:
                next_step = self.ask_customization_selection()
            else:
                next_step = self.ask_download_settings()
            if next_step is None:
                return None
            step = next_step

        argv = self.argv
        print(COMMAND_OUTPUT + shlex.join(argv))
        return argv