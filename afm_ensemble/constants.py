from __future__ import annotations

CLASS_NAME_TO_NORMALIZED = {
    "Diabetes": "Diabetes",
    "PGOV_Glaukom": "PGOV_Glaukom",
    "SklerózaMultiplex": "SklerozaMultiplex",
    "SucheOko": "SucheOko",
    "ZdraviLudia": "ZdraviLudia",
}

CLASS_NAME_TO_ID = {
    "Diabetes": 0,
    "PGOV_Glaukom": 1,
    "SklerózaMultiplex": 2,
    "SucheOko": 3,
    "ZdraviLudia": 4,
}

ID_TO_CLASS_NAME = {value: key for key, value in CLASS_NAME_TO_ID.items()}
ID_TO_NORMALIZED_CLASS_NAME = {
    CLASS_NAME_TO_ID[key]: value for key, value in CLASS_NAME_TO_NORMALIZED.items()
}

REQUIRED_CHANNEL_KEYS = ("zsensor", "amplitudeerror", "height")
OPTIONAL_CHANNEL_KEYS = ("phase", "height_2")

DEFAULT_FAMILY_ORDER = (
    "convnext_small_whole",
    "efficientnetv2_s_whole",
    "swin_small_whole",
    "convnext_tiny_patch_mil",
    "vit_small_patch_mil",
    "lightgbm_texture",
    "catboost_metadata",
)

WHOLE_IMAGE_FAMILIES = {
    "convnext_small_whole",
    "efficientnetv2_s_whole",
    "swin_small_whole",
}

PATCH_IMAGE_FAMILIES = {
    "convnext_tiny_patch_mil",
    "vit_small_patch_mil",
}

TABULAR_FAMILIES = {
    "lightgbm_texture",
    "catboost_metadata",
}

WHITELISTED_METADATA_FIELDS = {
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

