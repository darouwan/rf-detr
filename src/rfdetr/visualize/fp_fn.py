# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Side-by-side false positive and false negative visualization helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from supervision import BoxAnnotator, Color, Detections, LabelAnnotator, Position

from rfdetr.evaluation.fp_fn import ImageFPFNResult

_NORMAL_COLOR = Color(0, 200, 83)
_FP_COLOR = Color(255, 45, 45)
_FN_COLOR = Color(255, 140, 0)
_BOX_OPACITY = 0.55
_LABEL_OPACITY = 0.75
_HEADER_BG_RGB = (28, 28, 28)
_DIVIDER_RGB = (45, 45, 45)
_HEADER_TEXT_RGB = (240, 240, 240)


def _load_header_font(font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a Pillow font at ``font_size`` with a fallback for older Pillow builds."""
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _format_class_name(class_id: int, class_id_to_name: Mapping[int, str] | None) -> str:
    """Resolve a display name for ``class_id``."""
    if class_id_to_name is not None and class_id in class_id_to_name:
        name = class_id_to_name[class_id]
        if name:
            return name
    return str(class_id)


def _to_pil_rgb(image: Image.Image | NDArray[np.uint8]) -> Image.Image:
    """Ensure an annotated image is an RGB :class:`PIL.Image.Image`."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")


def _annotate_boxes(
    scene: Image.Image,
    boxes: NDArray[np.float32],
    labels: NDArray[np.int64],
    text_labels: list[str],
    *,
    color: Color,
    text_color: Color,
    thickness: int,
    text_scale: float,
    text_padding: int,
    box_opacity: float = _BOX_OPACITY,
    label_opacity: float = _LABEL_OPACITY,
) -> Image.Image:
    """Draw semi-transparent bounding boxes and labels onto ``scene`` when ``boxes`` is non-empty."""
    if len(boxes) == 0:
        return scene
    base = _to_pil_rgb(scene)
    detections = Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        class_id=np.asarray(labels, dtype=np.int64),
    )
    box_annotator = BoxAnnotator(color=color, thickness=thickness)
    label_annotator = LabelAnnotator(
        color=color,
        text_color=text_color,
        text_scale=text_scale,
        text_padding=text_padding,
        text_position=Position.TOP_LEFT,
    )
    box_layer = _to_pil_rgb(box_annotator.annotate(scene=base.copy(), detections=detections))
    blended = Image.blend(base, box_layer, alpha=box_opacity)
    label_layer = _to_pil_rgb(label_annotator.annotate(scene=blended.copy(), detections=detections, labels=text_labels))
    return Image.blend(blended, label_layer, alpha=label_opacity)


def _draw_header_panel(
    draw: ImageDraw.ImageDraw,
    *,
    x_offset: int,
    panel_width: int,
    header_height: int,
    title: str,
    legend_items: list[tuple[str, tuple[int, int, int]]],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draw a panel title and color swatches inside the top header band."""
    padding_x = max(8, panel_width // 40)
    center_y = header_height // 2
    cursor_x = x_offset + padding_x
    draw.text((cursor_x, center_y), title, fill=_HEADER_TEXT_RGB, font=font, anchor="lm")

    # Draw color legend swatches aligned to the right side of the panel header when space allows.
    swatch_size = max(8, header_height // 3)
    gap = max(6, swatch_size // 2)
    right_cursor = x_offset + panel_width - padding_x
    title_bbox = draw.textbbox((cursor_x, center_y), title, font=font, anchor="lm")
    min_legend_x = title_bbox[2] + padding_x

    for label, rgb in reversed(legend_items):
        label_bbox = draw.textbbox((0, 0), label, font=font)
        label_width = label_bbox[2] - label_bbox[0]
        item_width = swatch_size + gap // 2 + label_width
        item_left = right_cursor - item_width
        if item_left < min_legend_x:
            break
        draw.text((item_left + swatch_size + gap // 2, center_y), label, fill=_HEADER_TEXT_RGB, font=font, anchor="lm")
        swatch_top = center_y - swatch_size // 2
        draw.rectangle(
            [item_left, swatch_top, item_left + swatch_size, swatch_top + swatch_size],
            fill=rgb,
        )
        right_cursor = item_left - gap


def render_fp_fn_comparison(
    image: Image.Image,
    result: ImageFPFNResult,
    *,
    mode: Literal["fp", "fn"],
    class_id_to_name: Mapping[int, str] | None = None,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    image_name: str | None = None,
) -> Image.Image:
    """Render a side-by-side Ground Truth vs Prediction comparison image for FP or FN errors.

    - When ``mode == "fp"``: the left panel shows ground-truth boxes and the right panel shows model predictions with
      false-positive boxes highlighted in red (and true-positive boxes in green).
    - When ``mode == "fn"``: the left panel shows ground-truth boxes with false-negative (missed) boxes highlighted in
      orange (and matched ground-truth boxes in green), and the right panel shows the model predictions.

    Args:
        image: Source RGB image in original pixel coordinates.
        result: Per-image matching result produced by :func:`~rfdetr.evaluation.fp_fn.match_image_fp_fn`.
        mode: Comparison layout mode, ``"fp"`` or ``"fn"``.
        class_id_to_name: Optional mapping from class ID to human-readable class name.
        conf_threshold: Confidence threshold used for matching (shown in header metadata when space permits).
        iou_threshold: IoU threshold used for matching.
        image_name: Optional image identifier (unused in pixels; reserved for callers/diagnostics).

    Returns:
        Side-by-side RGB :class:`PIL.Image.Image` with left Ground Truth and right Prediction panels.

    Raises:
        ValueError: If ``mode`` is not ``"fp"`` or ``"fn"``.

    Examples:
        >>> import numpy as np
        >>> from rfdetr.evaluation.fp_fn import ImageFPFNResult
        >>> img = Image.new("RGB", (64, 64), (128, 128, 128))
        >>> empty_boxes = np.zeros((0, 4), dtype=np.float32)
        >>> empty_labels = np.zeros((0,), dtype=np.int64)
        >>> empty_scores = np.zeros((0,), dtype=np.float32)
        >>> res = ImageFPFNResult(
        ...     tp_boxes=empty_boxes,
        ...     tp_labels=empty_labels,
        ...     tp_scores=empty_scores,
        ...     fp_boxes=np.array([[10.0, 10.0, 30.0, 30.0]], dtype=np.float32),
        ...     fp_labels=np.array([0], dtype=np.int64),
        ...     fp_scores=np.array([0.85], dtype=np.float32),
        ...     matched_gt_boxes=empty_boxes,
        ...     matched_gt_labels=empty_labels,
        ...     fn_boxes=empty_boxes,
        ...     fn_labels=empty_labels,
        ... )
        >>> side_by_side = render_fp_fn_comparison(img, res, mode="fp")
        >>> side_by_side.size[0] > img.size[0] * 2
        True
    """
    if mode not in ("fp", "fn"):
        raise ValueError(f"mode must be 'fp' or 'fn', got {mode!r}.")
    del conf_threshold, iou_threshold, image_name  # kept in signature for caller parity and future header extensions

    base_rgb = image.convert("RGB")
    width, height = base_rgb.size
    scale_factor = max(min(width, height) / 640.0, 0.5)
    normal_thickness = max(1, round(scale_factor))
    highlight_thickness = max(1, round(1.5 * scale_factor))
    text_scale = min(max(0.32, 0.4 * scale_factor), 0.8)
    text_padding = max(2, round(2.5 * scale_factor))

    left_scene = base_rgb.copy()
    right_scene = base_rgb.copy()

    if mode == "fp":
        gt_text = [_format_class_name(int(label), class_id_to_name) for label in result.all_gt_labels.tolist()]
        left_scene = _annotate_boxes(
            left_scene,
            result.all_gt_boxes,
            result.all_gt_labels,
            gt_text,
            color=_NORMAL_COLOR,
            text_color=Color.BLACK,
            thickness=normal_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        tp_text = [
            f"{_format_class_name(int(label), class_id_to_name)} {score:.2f}"
            for label, score in zip(result.tp_labels.tolist(), result.tp_scores.tolist(), strict=True)
        ]
        right_scene = _annotate_boxes(
            right_scene,
            result.tp_boxes,
            result.tp_labels,
            tp_text,
            color=_NORMAL_COLOR,
            text_color=Color.BLACK,
            thickness=normal_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        fp_text = [
            f"FP: {_format_class_name(int(label), class_id_to_name)} {score:.2f}"
            for label, score in zip(result.fp_labels.tolist(), result.fp_scores.tolist(), strict=True)
        ]
        right_scene = _annotate_boxes(
            right_scene,
            result.fp_boxes,
            result.fp_labels,
            fp_text,
            color=_FP_COLOR,
            text_color=Color.WHITE,
            thickness=highlight_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        left_title = f"Ground Truth (GT: {len(result.all_gt_boxes)})"
        left_legend: list[tuple[str, tuple[int, int, int]]] = [("GT", _NORMAL_COLOR.as_rgb())]
        right_title = f"Prediction (TP: {len(result.tp_boxes)}, FP: {len(result.fp_boxes)})"
        right_legend: list[tuple[str, tuple[int, int, int]]] = [
            ("TP", _NORMAL_COLOR.as_rgb()),
            ("FP", _FP_COLOR.as_rgb()),
        ]
    else:
        matched_text = [_format_class_name(int(label), class_id_to_name) for label in result.matched_gt_labels.tolist()]
        left_scene = _annotate_boxes(
            left_scene,
            result.matched_gt_boxes,
            result.matched_gt_labels,
            matched_text,
            color=_NORMAL_COLOR,
            text_color=Color.BLACK,
            thickness=normal_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        fn_text = [f"FN: {_format_class_name(int(label), class_id_to_name)}" for label in result.fn_labels.tolist()]
        left_scene = _annotate_boxes(
            left_scene,
            result.fn_boxes,
            result.fn_labels,
            fn_text,
            color=_FN_COLOR,
            text_color=Color.BLACK,
            thickness=highlight_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        pred_text = [
            f"{_format_class_name(int(label), class_id_to_name)} {score:.2f}"
            for label, score in zip(result.all_pred_labels.tolist(), result.all_pred_scores.tolist(), strict=True)
        ]
        right_scene = _annotate_boxes(
            right_scene,
            result.all_pred_boxes,
            result.all_pred_labels,
            pred_text,
            color=_NORMAL_COLOR,
            text_color=Color.BLACK,
            thickness=normal_thickness,
            text_scale=text_scale,
            text_padding=text_padding,
        )

        left_title = f"Ground Truth (Matched: {len(result.matched_gt_boxes)}, FN: {len(result.fn_boxes)})"
        left_legend = [("Matched", _NORMAL_COLOR.as_rgb()), ("FN", _FN_COLOR.as_rgb())]
        right_title = f"Prediction ({len(result.all_pred_boxes)} pred)"
        right_legend = [("Pred", _NORMAL_COLOR.as_rgb())]

    header_height = max(28, round(40 * scale_factor))
    divider_width = max(4, round(8 * scale_factor))
    canvas_width = width * 2 + divider_width
    canvas_height = height + header_height

    canvas = Image.new("RGB", (canvas_width, canvas_height), _HEADER_BG_RGB)
    canvas.paste(left_scene, (0, header_height))
    canvas.paste(right_scene, (width + divider_width, header_height))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([width, header_height, width + divider_width - 1, canvas_height - 1], fill=_DIVIDER_RGB)

    font_size = max(11, min(22, round(width / 30)))
    font = _load_header_font(font_size)
    _draw_header_panel(
        draw,
        x_offset=0,
        panel_width=width,
        header_height=header_height,
        title=left_title,
        legend_items=left_legend,
        font=font,
    )
    _draw_header_panel(
        draw,
        x_offset=width + divider_width,
        panel_width=width,
        header_height=header_height,
        title=right_title,
        legend_items=right_legend,
        font=font,
    )
    return canvas


def save_fp_fn_comparison(
    image: Image.Image,
    result: ImageFPFNResult,
    output_path: str | Path,
    *,
    mode: Literal["fp", "fn"],
    class_id_to_name: Mapping[int, str] | None = None,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    image_name: str | None = None,
) -> Path:
    """Render and save a side-by-side FP/FN comparison image to ``output_path``.

    Args:
        image: Source RGB image in original pixel coordinates.
        result: Per-image matching result.
        output_path: Destination image path.
        mode: Comparison layout mode, ``"fp"`` or ``"fn"``.
        class_id_to_name: Optional mapping from class ID to class name.
        conf_threshold: Confidence threshold used for matching.
        iou_threshold: IoU threshold used for matching.
        image_name: Optional image identifier.

    Returns:
        Resolved :class:`~pathlib.Path` of the written image file.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_fp_fn_comparison(
        image,
        result,
        mode=mode,
        class_id_to_name=class_id_to_name,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        image_name=image_name,
    )
    rendered.save(destination)
    return destination


__all__: list[str] = [
    "render_fp_fn_comparison",
    "save_fp_fn_comparison",
]
