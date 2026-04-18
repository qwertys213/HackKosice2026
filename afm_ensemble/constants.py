from __future__ import annotations

from typing import Final

RAW_TO_CANONICAL_CLASS_NAME: Final[dict[str, str]] = {
    "Diabetes": "Diabetes",
    "PGOV_Glaukom": "PGOV_Glaukom",
    "Skler\u00f3zaMultiplex": "Skler\u00f3zaMultiplex",
    "SklerÃ³zaMultiplex": "Skler\u00f3zaMultiplex",
    "SklerÃƒÂ³zaMultiplex": "Skler\u00f3zaMultiplex",
    "SucheOko": "SucheOko",
    "ZdraviLudia": "ZdraviLudia",
}

CANONICAL_CLASS_NAME_TO_NORMALIZED: Final[dict[str, str]] = {
    "Diabetes": "Diabetes",
    "PGOV_Glaukom": "PGOV_Glaukom",
    "Skler\u00f3zaMultiplex": "SklerozaMultiplex",
    "SucheOko": "SucheOko",
    "ZdraviLudia": "ZdraviLudia",
}

# Backward-compatible alias retained for older imports.
CLASS_NAME_TO_NORMALIZED: Final[dict[str, str]] = CANONICAL_CLASS_NAME_TO_NORMALIZED

CLASS_NAME_TO_ID: Final[dict[str, int]] = {
    "Diabetes": 0,
    "PGOV_Glaukom": 1,
    "Skler\u00f3zaMultiplex": 2,
    "SucheOko": 3,
    "ZdraviLudia": 4,
}

ID_TO_CLASS_NAME: Final[dict[int, str]] = {value: key for key, value in CLASS_NAME_TO_ID.items()}
ID_TO_NORMALIZED_CLASS_NAME: Final[dict[int, str]] = {
    CLASS_NAME_TO_ID[name]: normalized
    for name, normalized in CANONICAL_CLASS_NAME_TO_NORMALIZED.items()
}

REQUIRED_CHANNEL_KEYS: Final[tuple[str, ...]] = ("zsensor", "amplitudeerror", "height")
OPTIONAL_CHANNEL_KEYS: Final[tuple[str, ...]] = ("phase", "height_2")
KNOWN_CHANNEL_KEYS: Final[tuple[str, ...]] = REQUIRED_CHANNEL_KEYS + OPTIONAL_CHANNEL_KEYS

CHANNEL_FILE_SUFFIXES: Final[dict[str, str]] = {
    "zsensor": "__zsensor.tiff",
    "amplitudeerror": "__amplitudeerror.tiff",
    "height": "__height.tiff",
    "phase": "__phase.tiff",
    "height_2": "__height_2.tiff",
}

DEFAULT_FAMILY_ORDER: Final[tuple[str, ...]] = (
    "convnext_small_whole",
    "efficientnetv2_s_whole",
    "swin_small_whole",
    "convnext_tiny_patch_mil",
    "vit_small_patch_mil",
    "channel_aware_convnext_tiny",
    "lightgbm_texture",
    "catboost_metadata",
)

WHOLE_IMAGE_FAMILIES: Final[set[str]] = {
    "convnext_small_whole",
    "efficientnetv2_s_whole",
    "swin_small_whole",
    "channel_aware_convnext_tiny",
}

PATCH_IMAGE_FAMILIES: Final[set[str]] = {
    "convnext_tiny_patch_mil",
    "vit_small_patch_mil",
}

MULTISCALE_IMAGE_FAMILIES: Final[set[str]] = {
    "convnext_tiny_multiscale_mil",
    "vit_small_multiscale_mil",
}

IMAGE_FAMILIES: Final[set[str]] = WHOLE_IMAGE_FAMILIES | PATCH_IMAGE_FAMILIES | MULTISCALE_IMAGE_FAMILIES

TEXTURE_FAMILIES: Final[set[str]] = {
    "lightgbm_texture",
    "linear_texture",
}

METADATA_FAMILIES: Final[set[str]] = {
    "catboost_metadata",
    "linear_metadata",
}

TABULAR_FAMILIES: Final[set[str]] = TEXTURE_FAMILIES | METADATA_FAMILIES

WHITELISTED_METADATA_FIELDS: Final[dict[str, tuple[str, str]]] = {
    "Start context": ("meta_start_context", "categorical"),
    "Data type": ("meta_data_type", "categorical"),
    "Frame direction": ("meta_frame_direction", "categorical"),
    "Capture start line": ("meta_capture_start_line", "numeric"),
    "Color Table Index": ("meta_color_table_index", "numeric"),
    "Aspect Ratio": ("meta_aspect_ratio", "categorical"),
    "Scan Line": ("meta_scan_line", "categorical"),
    "Line Direction": ("meta_line_direction", "categorical"),
    "Highpass": ("meta_highpass", "numeric"),
    "Lowpass": ("meta_lowpass", "numeric"),
    "Realtime Planefit": ("meta_realtime_planefit", "categorical"),
    "Offline Planefit": ("meta_offline_planefit", "categorical"),
    "Bytes/pixel": ("meta_bytes_per_pixel", "numeric"),
    "Valid data start X": ("meta_valid_data_start_x", "numeric"),
    "Valid data start Y": ("meta_valid_data_start_y", "numeric"),
    "Valid data len X": ("meta_valid_data_len_x", "numeric"),
    "Valid data len Y": ("meta_valid_data_len_y", "numeric"),
    "Tip x width correction factor": ("meta_tip_x_width_correction_factor", "numeric"),
    "Tip y width correction factor": ("meta_tip_y_width_correction_factor", "numeric"),
    "Tip x width correction factor sigma": (
        "meta_tip_x_width_correction_factor_sigma",
        "numeric",
    ),
    "Tip y width correction factor sigma": (
        "meta_tip_y_width_correction_factor_sigma",
        "numeric",
    ),
}

D4_TTA_VARIANTS: Final[tuple[str, ...]] = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "transpose_rot90",
    "transpose_rot180",
    "transpose_rot270",
)


def canonical_class_name(raw_name: str) -> str:
    return RAW_TO_CANONICAL_CLASS_NAME.get(raw_name, raw_name)


def normalized_class_name(raw_name: str) -> str:
    canonical = canonical_class_name(raw_name)
    return CANONICAL_CLASS_NAME_TO_NORMALIZED.get(canonical, canonical)


def class_id_from_name(raw_name: str) -> int:
    return CLASS_NAME_TO_ID[canonical_class_name(raw_name)]

