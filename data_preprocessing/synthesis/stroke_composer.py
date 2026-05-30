from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple

from PIL import Image

# Defaults
IMAGEMAGICK_CMD = "magick"
PROJECT_ROOT = Path(__file__).resolve().parent
# 默认笔画组件目录（实际仓库目录名为小写的 stroke_component）
DEFAULT_STK_ROOT = PROJECT_ROOT / "stroke_component"


class ImageMagickNotFound(RuntimeError):
    """Raised when ImageMagick is unavailable."""


def run_cmd(cmd: Sequence[str]) -> Tuple[int, bytes, bytes]:
    """Run a command and return (code, stdout, stderr)."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    return p.returncode, out, err


def ensure_imagemagick_available() -> str:
    """Ensure ImageMagick is available and return the command name."""
    global IMAGEMAGICK_CMD
    for cmd in ("magick", "convert"):
        try:
            ret, _, _ = run_cmd([cmd, "-version"])
            if ret == 0:
                IMAGEMAGICK_CMD = cmd
                return cmd
        except Exception:
            continue
    raise ImageMagickNotFound(
        "ImageMagick 未找到。请安装并确保 'magick' 或 'convert' 在 PATH 中。"
    )


def emf_to_png_bytes(emf_path: str | os.PathLike[str], target_w: int | None = None, target_h: int | None = None, density: int = 300) -> bytes:
    """Convert EMF file to PNG bytes with transparent background."""
    emf_path = str(emf_path)
    if not os.path.exists(emf_path):
        raise FileNotFoundError(emf_path)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = tmp.name
    density_args = ["-density", str(density)] if density else []
    resize_arg = None
    if target_w or target_h:
        if target_w and target_h:
            resize_arg = f"{target_w}x{target_h}"
        elif target_w:
            resize_arg = f"{target_w}x"
        else:
            resize_arg = f"x{target_h}"

    cmd = [IMAGEMAGICK_CMD, *density_args, emf_path, "-alpha", "on", "-background", "none"]
    if resize_arg:
        cmd += ["-resize", resize_arg]
    cmd += [tmp_png]
    ret, _, err = run_cmd(cmd)
    if ret != 0:
        alt_cmd = ["convert", *density_args, emf_path, "-alpha", "on", "-background", "none"]
        if resize_arg:
            alt_cmd += ["-resize", resize_arg]
        alt_cmd += [tmp_png]
        ret2, _, err2 = run_cmd(alt_cmd)
        if ret2 != 0:
            raise RuntimeError(
                f"ImageMagick failed:\n{err.decode('utf-8', errors='ignore')}\n{err2.decode('utf-8', errors='ignore')}"
            )
    data = Path(tmp_png).read_bytes()
    try:
        os.remove(tmp_png)
    except OSError:
        pass
    return data


def compute_raw_bbox(nodes: Iterable[dict]) -> Tuple[float, float, float, float, bool]:
    """Compute bounding box and detect coordinate mode."""
    xs: List[float] = []
    ys: List[float] = []
    x2: List[float] = []
    y2: List[float] = []
    for n in nodes:
        try:
            dx = float(n.get("DistX", 0) or 0)
            dy = float(n.get("DistY", 0) or 0)
            dw = float(n.get("DistWidth", 0) or 0)
            dh = float(n.get("DistHeight", 0) or 0)
        except Exception:
            dx = dy = dw = dh = 0.0
        xs.append(dx)
        ys.append(dy)
        x2.append(dx + dw)
        y2.append(dy + dh)
    if not xs:
        return (0, 0, 1, 1, True)
    minx, miny, maxx, maxy = min(xs), min(ys), max(x2), max(y2)
    is_relative = max(xs + ys + x2 + y2) <= 1.0
    return (minx, miny, maxx, maxy, is_relative)


def compute_canvas_size_from_bbox(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    is_relative: bool,
    min_px: int,
    max_px: int,
    base_scale: int = 512,
) -> Tuple[int, int, float, str]:
    """Calculate canvas size and scale factor from bbox."""
    width = maxx - minx
    height = maxy - miny
    if width <= 0:
        width = 1.0
    if height <= 0:
        height = 1.0
    if is_relative:
        raw_w = width * base_scale
        raw_h = height * base_scale
        mode = "relative"
    else:
        raw_w = width
        raw_h = height
        mode = "absolute"

    raw_w = max(1.0, raw_w)
    raw_h = max(1.0, raw_h)

    scale_up = max(1.0, float(min_px) / max(raw_w, raw_h))
    scale_down = min(1.0, float(max_px) / max(raw_w * scale_up, raw_h * scale_up))
    final_scale = scale_up * scale_down
    canvas_w = max(min_px, min(max_px, int(round(raw_w * final_scale))))
    canvas_h = max(min_px, min(max_px, int(round(raw_h * final_scale))))
    return canvas_w, canvas_h, final_scale, mode


@dataclass
class RenderResult:
    image_path: Path
    char_id: str
    char_name: str
    split: str


class StrokeComposer:
    """Compose characters from stroke components for augmentation pipelines."""

    def __init__(
        self,
        font_root: Path | str = DEFAULT_STK_ROOT,
        min_px: int = 128,
        max_px: int = 2048,
        base_scale: int = 512,
        coord_mode: str = "auto",
        emf_density: int = 1000,
    ) -> None:
        self.font_root = Path(font_root)
        self.min_px = min_px
        self.max_px = max_px
        self.base_scale = base_scale
        self.coord_mode = coord_mode
        self.emf_density = emf_density
        ensure_imagemagick_available()

    @staticmethod
    def load_config(config_path: Path) -> List[dict]:
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("配置文件格式错误：应该是数组格式")
        if not data:
            raise ValueError("配置文件中没有找到字符数据")
        return data

    def compose_split(
        self,
        chars: Sequence[dict],
        font_choices: List[Tuple[str, float]],
        output_dir: Path,
        rng,
        split_name: str,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> List[RenderResult]:
        output_dir.mkdir(parents=True, exist_ok=True)
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        results: List[RenderResult] = []
        total = sum(weight for _, weight in font_choices if weight > 0)
        if total <= 0:
            raise ValueError("字体权重需大于 0")

        for idx, char_data in enumerate(chars):
            char_id = char_data.get("char_id", f"char_{idx}")
            char_id_str = str(char_id)
            qchar = char_data.get("qchar", {})
            char_name = qchar.get("Title", "") or qchar.get("InputText", "")
            nodes = char_data.get("nodes", [])
            if not nodes:
                continue

            font_folder = self._choose_font_folder(font_choices, total, rng)
            stk_folder = self.font_root / font_folder
            if not stk_folder.is_dir():
                raise FileNotFoundError(f"EMF 资源文件夹未找到: {stk_folder}")

            canvas_rgba, _ = render_character(
                char_id_str,
                char_name,
                nodes,
                str(stk_folder),
                min_px=self.min_px,
                max_px=self.max_px,
                base_scale=self.base_scale,
                coord_mode_auto=self.coord_mode,
                emf_density=self.emf_density,
            )
            safe_char_id = "".join(c for c in char_id_str if c.isalnum() or c in ("_", "-"))
            out_img_path = images_dir / f"char_{safe_char_id}.png"
            canvas_rgba.save(out_img_path, format="PNG")
            results.append(RenderResult(out_img_path, char_id_str, char_name, split_name))
            if progress_callback:
                progress_callback(idx + 1, len(chars))
        return results

    @staticmethod
    def _choose_font_folder(font_choices: List[Tuple[str, float]], total: float, rng) -> str:
        pick = rng.random() * total
        cumulative = 0.0
        for folder, weight in font_choices:
            if weight <= 0:
                continue
            cumulative += weight
            if pick <= cumulative:
                return folder
        return font_choices[-1][0]


def render_character(
    char_id: str,
    char_name: str,
    nodes: Sequence[dict],
    stk_folder: str,
    min_px: int,
    max_px: int,
    base_scale: int,
    coord_mode_auto: str,
    emf_density: int = 300,
):
    """Render a character image from stroke nodes."""
    minx, miny, maxx, maxy, is_relative_flag = compute_raw_bbox(nodes)
    if coord_mode_auto in ("absolute", "relative"):
        is_relative = coord_mode_auto == "relative"
    else:
        is_relative = is_relative_flag

    canvas_w, canvas_h, scale_factor, mode = compute_canvas_size_from_bbox(
        minx, miny, maxx, maxy, is_relative, min_px, max_px, base_scale
    )

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 0))
    meta = {
        "char_id": char_id,
        "char_name": char_name,
        "nodes": [],
        "canvas_w": canvas_w,
        "canvas_h": canvas_h,
        "coord_mode": mode,
        "bbox_raw": [minx, miny, maxx, maxy],
        "scale_factor": scale_factor,
    }

    for n in nodes:
        file_name = n.get("FileName") or n.get("file_name") or None
        if file_name is None:
            stroke_id = n.get("StrokeID") or n.get("stroke_id")
            if stroke_id:
                candidate = os.path.join(stk_folder, f"{stroke_id}.emf")
                if os.path.exists(candidate):
                    file_name = os.path.basename(candidate)

        try:
            dx = float(n.get("DistX", 0) or 0)
            dy = float(n.get("DistY", 0) or 0)
            dw = float(n.get("DistWidth", 0) or 0)
            dh = float(n.get("DistHeight", 0) or 0)
        except Exception:
            dx = dy = dw = dh = 0.0

        px = int(round((dx - minx) * scale_factor))
        py = int(round((dy - miny) * scale_factor))
        pw = int(round(dw * scale_factor))
        ph = int(round(dh * scale_factor))

        if pw <= 0:
            pw = max(4, int(round(0.05 * max(canvas_w, canvas_h))))
        if ph <= 0:
            ph = max(4, int(round(0.05 * max(canvas_w, canvas_h))))

        node_meta = dict(n)
        node_meta["FileName"] = file_name or n.get("FileName") or n.get("file_name")
        node_meta["DistX"] = dx
        node_meta["DistY"] = dy
        node_meta["DistWidth"] = dw
        node_meta["DistHeight"] = dh
        node_meta["pixel_x"] = px
        node_meta["pixel_y"] = py
        node_meta["pixel_w"] = pw
        node_meta["pixel_h"] = ph

        if file_name:
            emf_path = os.path.join(stk_folder, file_name)
            if not os.path.exists(emf_path):
                emf_path = os.path.join(stk_folder, os.path.basename(file_name))
            if os.path.exists(emf_path):
                try:
                    png_bytes = emf_to_png_bytes(
                        emf_path, target_w=pw, target_h=ph, density=emf_density
                    )
                    im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
                    im = im.resize((pw, ph), Image.LANCZOS)
                    canvas.paste(im, (px, py), im)
                    node_meta["rendered"] = True
                except Exception as e:  # noqa: PERF203
                    node_meta["rendered"] = False
                    node_meta["render_err"] = str(e)
            else:
                node_meta["rendered"] = False
                node_meta["render_err"] = f"file not found: {emf_path}"
        else:
            node_meta["rendered"] = False
            node_meta["render_err"] = "no filename"

        meta["nodes"].append(node_meta)

    return canvas, meta
