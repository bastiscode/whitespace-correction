import logging
import math
import os
import platform
import re
import shutil
import urllib.request
import zipfile
from typing import Any

import torch
import yaml
from tqdm import tqdm

_LOG_FORMAT = "%(asctime)s [%(name)s] [%(levelname)s] %(message)s"
_ENV_REGEX = re.compile(r"env\(([A-Z0-9_]+):?(.*?)\)")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.propagate = False
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _replace_env(value: Any) -> Any:
    if isinstance(value, list):
        return [_replace_env(v) for v in value]
    elif isinstance(value, dict):
        return {k: _replace_env(v) for k, v in value.items()}
    elif not isinstance(value, str) or _ENV_REGEX.search(value) is None:
        return value
    value = _ENV_REGEX.sub(lambda m: os.environ.get(m.group(1), m.group(2)), value)
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def load_config(path: str) -> Any:
    """
    Loads a yaml config, replacing env(ENV_VAR:default) with the value of the
    environment variable ENV_VAR, or default if it is not set.
    """
    with open(path, "r", encoding="utf8") as inf:
        return _replace_env(yaml.safe_load(inf))


def download_zip(name: str, url: str, download_dir: str, zip_dir: str, force_download: bool) -> None:
    """
    Downloads a zip file into the download directory (if not already
    downloaded) and extracts it into zip_dir (if not already extracted).
    """
    logger = get_logger("WHITESPACE CORRECTION DOWNLOAD")
    zip_file_path = os.path.join(download_dir, url.split("/")[-1])
    if force_download or not os.path.exists(zip_file_path):
        os.makedirs(download_dir, exist_ok=True)
        logger.info(f"downloading {name} from {url} to download directory {download_dir}")
        try:
            with urllib.request.urlopen(url) as response, open(zip_file_path, "wb") as of:
                pbar = tqdm(
                    desc=f"downloading {name}",
                    total=int(response.headers.get("content-length", 0)) or None,
                    ascii=True,
                    leave=False,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1000,
                )
                while data := response.read(1024 * 1024):
                    of.write(data)
                    pbar.update(len(data))
                pbar.close()
        except BaseException:
            if os.path.exists(zip_file_path):
                os.remove(zip_file_path)
            raise
    else:
        logger.info(f"{name} is already downloaded to download directory {download_dir}")

    if force_download or not os.path.exists(zip_dir):
        shutil.rmtree(zip_dir, ignore_errors=True)
        with zipfile.ZipFile(zip_file_path, "r") as zip_file:
            zip_file.extractall(zip_dir)


def cpu_info() -> str:
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf8") as inf:
                for line in inf:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor()


def gpu_info(device: torch.device | str | int) -> str:
    props = torch.cuda.get_device_properties(device)
    return (
        f"{props.name} ({props.total_memory // 1024 // 1024:,}MiB memory, "
        f"{props.major}.{props.minor} compute capability, "
        f"{props.multi_processor_count} multiprocessors)"
    )


def device_info(device: torch.device) -> str:
    return gpu_info(device) if device.type == "cuda" else cpu_info()


def cpu_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def generate_table(headers: list[str], data: list[list[str]], max_column_width: int = 48) -> str:
    """
    Generates a markdown table, wrapping cells longer than max_column_width.
    """
    widths = [
        min(max_column_width, max(3, len(header), *(len(row[i]) for row in data)))
        for i, header in enumerate(headers)
    ]

    def _row(cells: list[str]) -> list[str]:
        num_lines = max(math.ceil(len(cell) / max_column_width) for cell in cells)
        return [
            "| " + " | ".join(
                cell[i * max_column_width:(i + 1) * max_column_width].ljust(width)
                for cell, width in zip(cells, widths)
            ) + " |"
            for i in range(max(1, num_lines))
        ]

    lines = _row(headers)
    lines.append("| " + " | ".join("-" * w for w in widths) + " |")
    for row in data:
        lines.extend(_row(row))
    return "\n".join(lines)
