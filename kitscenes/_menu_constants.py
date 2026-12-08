ENV_ROOT = "KITSCENES_ROOT"
# The splits in menu order; the menu offers the splits of the manifest, these first (kitscenes.splits).
SCENE_SPLITS = ("val", "train", "test", "test-e2e", "overlap_train_val")
CITIES = ("Karlsruhe", "Frankfurt", "Sindelfingen")
LIDAR_CHOICES = ("velodyne and hesai", "velodyne", "hesai")
MODALITY_MODE_CHOICES = ("All Cameras and LiDARs", "No Cameras and LiDARs", "Custom selection")
CAMERA_MODALITIES = (
    "ring-cameras",
    "base-cameras",
    "front-camera",
)
LIDAR_MODALITIES = ("lidar-top",)
MODALITY_ITEMS = CAMERA_MODALITIES + LIDAR_MODALITIES
MODALITY_CHOICES = MODALITY_ITEMS
# "default" passes no --images: a new root gets the release's images, an existing one keeps its recipe.
IMAGE_CHOICES = ("default", "original", "half", "quarter", "eighth", "full")
DEFAULT_JOBS = 8  # kitscenes download --jobs
FINISH_LABEL = "Finish"

SCENE_EXAMPLE_CITY_IDS = (
    "d0d0d336-1b26-abe5-3926-3e334fc2c5ec",
    "d663c105-af0c-b79a-7156-5285632483d3",
    "dda6802f-9e7b-df89-0f5f-f3382a674e55",
)

MENU_TEXT = {
    "root_env_set": "$KITSCENES_ROOT is set: {path}",
    "root_env_not_set": "$KITSCENES_ROOT not set.",
    "root_path": "Dataset root path:",
    "root_empty": "The root path cannot be empty.",
    "scene_filter": "Select from: ",
    "scene_splits": "Select splits:",
    "scene_ids": "Enter scene IDs (separate with spaces):",
    "scene_quick_start": "quick start",
    "scene_example_one": "one example scene",
    "scene_examples_each_city": "one example from each city",
    "scene_cities": "Select cities:",
    "customization_title": "Customization:",
    "customization_lidar": "LiDAR generation:",
    "customization_where": "Enter attributes (separated by spaces):",
    "customization_where_help": "  Specify attributes from scene table",
    "customization_where_path": "  Columns: docs/scene_table.md (e.g. weather, dark, max_speed_mps)",
    "customization_where_example": "  Example: weather=rain",
    "customization_modalities": "Select modalities:",
    "customization_aerial": "Select an aerial option:",
    "download_title": "Download settings:",
    "overview_title": "Overview",
    "overview_no_selections": "No selections yet",
    "overview_selection_section": "Selection",
    "overview_customization_section": "Customization",
    "overview_download_section": "Download settings",
    "overview_assignment": " = ",
    "overview_indent": "  ",
    "overview_section_separator": ":",
    "overview_root": "root",
    "overview_splits": "splits",
    "overview_scenes": "scenes",
    "overview_cities": "cities",
    "overview_lidar_type": "lidar_type",
    "overview_attributes": "attributes",
    "overview_modalities": "modalities",
    "overview_aerial_data": "aerial_data",
    "overview_max_gb": "max_gb",
    "overview_images": "images",
    "overview_jobs": "jobs",
    "overview_dry_run": "dry_run",
    "overview_all": "all",
    "overview_none": "none",
    "overview_no_limit": "no limit",
    "overview_lidar_default": "velodyne + hesai",
    "images_default": "default (release images, or the root's recipe)",
    "overview_enabled": "enabled",
    "overview_disabled": "disabled",
    "download_max_gb_section": "Max. downloadsize GB",
    "download_dry_run_section": "do dry run",
    "download_images_section": "image resolution",
    "download_jobs_section": "download jobs",
    "download_max_gb": "Maximum total size in GB (empty = no limit):",
    "download_dry_run": "Dry run only?",
    "download_images": "Camera image recipe:",
    "download_jobs": "Number of parallel downloads:",
    "download_estimated": "Estimated selection:",
    "error_max_gb": "Enter a number greater than 0.",
    "error_max_gb_invalid": "Invalid number; the previous value was kept.",
    "error_jobs": "Enter an integer greater than or equal to 1.",
    "error_jobs_invalid": "Invalid number; the previous value was kept.",
    "error_size": "Size estimation unavailable: {err}",
    "temp_prefix": "kitscenes-menu-",
    "breadcrumb_scene": "scene selection",
    "breadcrumb_customization": "customization",
    "breadcrumb_download": "download settings",
    "breadcrumb_separator": " > ",
    "breadcrumb_estimate": " [~ {estimate}]",
    "breadcrumb_keys": "Use keys to jump to a previous step",
    "menu_separator": "----------------------------------------",
    "menu_prompt_template": (
        "{breadcrumb}\n{keys}\n{separator}\n{overview_title}\n{overview}\n{separator}\n{selection_title}"
    ),
    "menu_prompt_template_no_navigation": (
        "{breadcrumb}\n{separator}\n{overview_title}\n{overview}\n{separator}\n{selection_title}"
    ),
}

MENU_VALUES = {
    "root_use_env": "Use this path",
    "root_use_other": "Use a different path",
    "scene_splits": "splits",
    "scene_ids": "scene IDs",
    "scene_all": "download all",
    "scene_quick_start": "__quick_start_example_scene__",
    "scene_example_id": "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7",
    "scene_examples_each_city": "__quick_start_each_city__",
    "aerial": "aerial",
    "finish": "finish",
    "aerial_all": "aerial-features",
    "aerial_no_features": "no-aerial-features",
    "aerial_none": "no-aerial",
    "aerial_default": "aerial-default",
    "aerial_default_title": "default (DOP20; DINOv3 features with a full download)",
    "aerial_all_title": "DINOv3 aerial features and DOP20",
    "aerial_no_features_title": "DOP20 only",
    "aerial_none_title": "no aerial data",
    "download_max_gb": "max_gb",
    "download_dry_run": "dry_run",
    "download_images": "images",
    "download_jobs": "jobs",
    "download": "download",
    "splits": "--splits",
    "scenes": "--scenes",
    "cities": "--cities",
    "cities_all": "all",
    "lidar": "--lidar",
    "where": "--where",
    "modalities": "--components",
    "max_gb": "--max-gb",
    "dry_run": "--dry-run",
    "images": "--images",
    "jobs": "--jobs",
    "jump_scene": "__jump_to_step_1__",
    "jump_customization": "__jump_to_step_2__",
    "jump_download": "__jump_to_step_3__",
}

COMMAND_OUTPUT = "Generated command: kitscenes "
ANSI_CLEAR_SCREEN = "\033[2J\033[H"
