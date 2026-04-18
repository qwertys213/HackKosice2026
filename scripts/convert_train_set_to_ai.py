from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tifffile import imwrite


RAW_IGNORE_SUFFIXES = {".bin", ".db"}
HEADER_CHUNK_SIZE = 131072
HEADER_END_MARKER = b"\\*File list end"
CHANNEL_PATTERN = re.compile(
    r"\\\*Ciao image list\r?\n"
    r"(?P<body>.*?)"
    r"\\@2:Image Data: .*?\[(?P<channel>[^\]]+)\]\s*\"(?P<label>[^\"]*)\"",
    re.S,
)


@dataclass
class ChannelSpec:
    channel: str
    label: str
    offset: int
    length: int
    bytes_per_pixel: int
    width: int
    height: int
    valid_x: int
    valid_y: int
    valid_width: int
    valid_height: int
    block_metadata: dict[str, str]


def sanitize_channel_name(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").lower()
    return sanitized or "channel"


def parse_value(body: str, key: str, default: str | None = None) -> str | None:
    match = re.search(rf"\\{re.escape(key)}:\s*(.+)", body)
    if match:
        return match.group(1).strip()
    return default


def parse_int(body: str, key: str, default: int | None = None) -> int | None:
    value = parse_value(body, key)
    if value is None:
        return default
    match = re.search(r"-?\d+", value)
    return int(match.group(0)) if match else default


def read_header_bytes(path: Path) -> bytes:
    with path.open("rb") as fh:
        chunk = fh.read(HEADER_CHUNK_SIZE)

    marker_index = chunk.find(HEADER_END_MARKER)
    if marker_index == -1:
        raise ValueError(f"Could not find file-list end marker in header: {path}")

    line_end = chunk.find(b"\n", marker_index)
    if line_end == -1:
        line_end = marker_index + len(HEADER_END_MARKER)

    return chunk[: line_end + 1]


def parse_scan_file(path: Path) -> tuple[str, list[ChannelSpec]]:
    header_bytes = read_header_bytes(path)
    header_text = header_bytes.decode("latin1", errors="ignore")

    channels: list[ChannelSpec] = []
    for match in CHANNEL_PATTERN.finditer(header_text):
        body = match.group("body")
        width = parse_int(body, "Samps/line")
        height = parse_int(body, "Number of lines")
        if width is None or height is None:
            raise ValueError(f"Missing image dimensions in {path}")

        valid_x = parse_int(body, "Valid data start X", 0) or 0
        valid_y = parse_int(body, "Valid data start Y", 0) or 0
        valid_width = parse_int(body, "Valid data len X", width) or width
        valid_height = parse_int(body, "Valid data len Y", height) or height

        block_metadata: dict[str, str] = {}
        for line in body.splitlines():
            if not line.startswith("\\"):
                continue
            payload = line[1:]
            if ":" not in payload:
                continue
            key, value = payload.split(":", 1)
            block_metadata[key.strip()] = value.strip()

        channels.append(
            ChannelSpec(
                channel=match.group("channel"),
                label=match.group("label"),
                offset=parse_int(body, "Data offset") or 0,
                length=parse_int(body, "Data length") or 0,
                bytes_per_pixel=parse_int(body, "Bytes/pixel") or 0,
                width=width,
                height=height,
                valid_x=valid_x,
                valid_y=valid_y,
                valid_width=valid_width,
                valid_height=valid_height,
                block_metadata=block_metadata,
            )
        )

    if not channels:
        raise ValueError(f"No image blocks found in {path}")

    return header_text, channels


def load_channel_array(path: Path, spec: ChannelSpec) -> np.ndarray:
    dtype_map = {1: np.dtype("i1"), 2: np.dtype("<i2"), 4: np.dtype("<i4")}
    dtype = dtype_map.get(spec.bytes_per_pixel)
    if dtype is None:
        raise ValueError(
            f"Unsupported bytes-per-pixel value {spec.bytes_per_pixel} in {path}"
        )

    expected_pixels = spec.width * spec.height
    expected_bytes = expected_pixels * spec.bytes_per_pixel
    if spec.length < expected_bytes:
        raise ValueError(
            f"Image block shorter than expected in {path}: "
            f"{spec.length} < {expected_bytes}"
        )

    with path.open("rb") as fh:
        fh.seek(spec.offset)
        block = fh.read(expected_bytes)

    array = np.frombuffer(block, dtype=dtype).reshape(spec.height, spec.width)
    return array[
        spec.valid_y : spec.valid_y + spec.valid_height,
        spec.valid_x : spec.valid_x + spec.valid_width,
    ].copy()


def write_channel_tiff(
    source_path: Path,
    destination: Path,
    array: np.ndarray,
    spec: ChannelSpec,
) -> None:
    description = {
        "source_file": source_path.name,
        "source_relative_path": str(source_path),
        "channel": spec.channel,
        "label": spec.label,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "offset": spec.offset,
        "length": spec.length,
        "bytes_per_pixel": spec.bytes_per_pixel,
        "valid_region": {
            "x": spec.valid_x,
            "y": spec.valid_y,
            "width": spec.valid_width,
            "height": spec.valid_height,
        },
        "metadata": spec.block_metadata,
    }
    imwrite(
        destination,
        array,
        photometric="minisblack",
        compression="zlib",
        description=json.dumps(description, ensure_ascii=True),
    )


def convert_preview(path: Path, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as image:
        image.save(destination, format="PNG", optimize=False)
        width, height = image.size
        mode = image.mode

    return {
        "kind": "preview",
        "source": str(path),
        "output": str(destination),
        "width": width,
        "height": height,
        "mode": mode,
    }


def convert_raw_scan(
    source_root: Path,
    source_path: Path,
    output_root: Path,
) -> list[dict[str, Any]]:
    relative_parent = source_path.parent.relative_to(source_root)
    stem = source_path.name
    output_dir = output_root / relative_parent
    output_dir.mkdir(parents=True, exist_ok=True)

    header_text, channels = parse_scan_file(source_path)
    metadata_path = output_dir / f"{stem}__metadata.json"
    header_path = output_dir / f"{stem}__header.txt"

    metadata_payload = {
        "source_file": source_path.name,
        "source_relative_path": str(source_path.relative_to(source_root)),
        "channel_count": len(channels),
        "channels": [asdict(channel) for channel in channels],
    }
    metadata_path.write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    header_path.write_text(header_text, encoding="utf-8")

    manifest_rows: list[dict[str, Any]] = []
    used_channel_names: set[str] = set()
    for spec in channels:
        channel_name = sanitize_channel_name(spec.channel)
        if channel_name in used_channel_names:
            label_name = sanitize_channel_name(spec.label)
            if label_name and label_name not in used_channel_names:
                channel_name = label_name
            else:
                suffix = 2
                while f"{channel_name}_{suffix}" in used_channel_names:
                    suffix += 1
                channel_name = f"{channel_name}_{suffix}"
        used_channel_names.add(channel_name)
        destination = output_dir / f"{stem}__{channel_name}.tiff"
        array = load_channel_array(source_path, spec)
        write_channel_tiff(source_path.relative_to(source_root), destination, array, spec)

        manifest_rows.append(
            {
                "kind": "raw_channel",
                "source": str(source_path),
                "output": str(destination),
                "channel": spec.channel,
                "label": spec.label,
                "width": int(array.shape[1]),
                "height": int(array.shape[0]),
                "dtype": str(array.dtype),
            }
        )

    manifest_rows.append(
        {
            "kind": "metadata",
            "source": str(source_path),
            "output": str(metadata_path),
            "header_output": str(header_path),
            "channel_count": len(channels),
        }
    )
    return manifest_rows


def classify_source(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".bmp":
        return "preview"
    if suffix in RAW_IGNORE_SUFFIXES or path.name.lower() == "thumbs.db":
        return "ignore"
    return "raw"


def build_output_root(output_root: Path, force: bool) -> None:
    if output_root.exists():
        if not force:
            raise FileExistsError(
                f"Output directory already exists: {output_root}. "
                "Use --force to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert TRAIN_SET AFM scans into AI-friendly lossless files."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("TRAIN_SET"),
        help="Source dataset root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("TRAIN_SET_AI"),
        help="Converted dataset root.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the output directory if it already exists.",
    )
    args = parser.parse_args()

    source_root = args.input.resolve()
    output_root = args.output.resolve()

    if not source_root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {source_root}")

    build_output_root(output_root, args.force)

    manifest: list[dict[str, Any]] = []
    counters = {"raw_files": 0, "preview_files": 0, "ignored_files": 0}

    for source_path in sorted(source_root.rglob("*")):
        if not source_path.is_file():
            continue

        classification = classify_source(source_path)
        if classification == "ignore":
            counters["ignored_files"] += 1
            continue

        relative_parent = source_path.parent.relative_to(source_root)
        output_dir = output_root / relative_parent

        if classification == "preview":
            counters["preview_files"] += 1
            destination = output_dir / f"{source_path.stem}.png"
            manifest.append(convert_preview(source_path, destination))
            continue

        counters["raw_files"] += 1
        manifest.extend(convert_raw_scan(source_root, source_path, output_root))

    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "input_root": str(source_root),
        "output_root": str(output_root),
        "raw_files": counters["raw_files"],
        "preview_files": counters["preview_files"],
        "ignored_files": counters["ignored_files"],
        "manifest_entries": len(manifest),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
