# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Per-image false positive and false negative matching for evaluation diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torchvision.ops import box_iou

from rfdetr.evaluation.matching import _compute_mask_iou

_EMPTY_BOXES = np.zeros((0, 4), dtype=np.float32)
_EMPTY_LABELS = np.zeros((0,), dtype=np.int64)
_EMPTY_SCORES = np.zeros((0,), dtype=np.float32)


def validate_fp_fn_thresholds(conf_threshold: float, iou_threshold: float) -> tuple[float, float]:
    """Validate confidence and IoU thresholds for FP/FN matching.

    Args:
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.

    Returns:
        Normalized ``(conf_threshold, iou_threshold)`` floats.

    Raises:
        TypeError: If either threshold is a boolean or not a real number.
        ValueError: If either threshold is non-finite or outside ``[0.0, 1.0]``.

    Examples:
        >>> validate_fp_fn_thresholds(0.5, 0.5)
        (0.5, 0.5)
    """
    validated: list[float] = []
    for name, raw_value in (("conf_threshold", conf_threshold), ("iou_threshold", iou_threshold)):
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float, np.number)):
            raise TypeError(f"{name} must be a real number in [0.0, 1.0], got {type(raw_value).__name__}.")
        value = float(raw_value)
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {raw_value!r}.")
        validated.append(value)
    return validated[0], validated[1]


@dataclass(frozen=True)
class ImageFPFNResult:
    """Matched TP, FP, matched GT, and FN detections/targets for a single image.

    All boxes are absolute ``[x1, y1, x2, y2]`` pixel coordinates in original image space.
    """

    tp_boxes: NDArray[np.float32]
    tp_labels: NDArray[np.int64]
    tp_scores: NDArray[np.float32]
    fp_boxes: NDArray[np.float32]
    fp_labels: NDArray[np.int64]
    fp_scores: NDArray[np.float32]
    matched_gt_boxes: NDArray[np.float32]
    matched_gt_labels: NDArray[np.int64]
    fn_boxes: NDArray[np.float32]
    fn_labels: NDArray[np.int64]

    @property
    def has_fp(self) -> bool:
        """Whether the image contains at least one false positive prediction."""
        return len(self.fp_boxes) > 0

    @property
    def has_fn(self) -> bool:
        """Whether the image contains at least one false negative ground truth."""
        return len(self.fn_boxes) > 0

    @property
    def all_gt_boxes(self) -> NDArray[np.float32]:
        """All non-crowd ground-truth boxes in the image."""
        return _concat_boxes(self.matched_gt_boxes, self.fn_boxes)

    @property
    def all_gt_labels(self) -> NDArray[np.int64]:
        """All non-crowd ground-truth labels aligned with :attr:`all_gt_boxes`."""
        return _concat_labels(self.matched_gt_labels, self.fn_labels)

    @property
    def all_pred_boxes(self) -> NDArray[np.float32]:
        """All thresholded non-ignored predicted boxes in the image."""
        return _concat_boxes(self.tp_boxes, self.fp_boxes)

    @property
    def all_pred_labels(self) -> NDArray[np.int64]:
        """All thresholded non-ignored predicted labels aligned with :attr:`all_pred_boxes`."""
        return _concat_labels(self.tp_labels, self.fp_labels)

    @property
    def all_pred_scores(self) -> NDArray[np.float32]:
        """All thresholded non-ignored predicted scores aligned with :attr:`all_pred_boxes`."""
        return _concat_scores(self.tp_scores, self.fp_scores)


def _concat_boxes(first: NDArray[np.float32], second: NDArray[np.float32]) -> NDArray[np.float32]:
    if len(first) == 0 and len(second) == 0:
        return _EMPTY_BOXES.copy()
    if len(first) == 0:
        return second
    if len(second) == 0:
        return first
    return np.concatenate([first, second], axis=0)


def _concat_labels(first: NDArray[np.int64], second: NDArray[np.int64]) -> NDArray[np.int64]:
    if len(first) == 0 and len(second) == 0:
        return _EMPTY_LABELS.copy()
    if len(first) == 0:
        return second
    if len(second) == 0:
        return first
    return np.concatenate([first, second], axis=0)


def _concat_scores(first: NDArray[np.float32], second: NDArray[np.float32]) -> NDArray[np.float32]:
    if len(first) == 0 and len(second) == 0:
        return _EMPTY_SCORES.copy()
    if len(first) == 0:
        return second
    if len(second) == 0:
        return first
    return np.concatenate([first, second], axis=0)


def _compute_class_iou_matrix(
    pred: Mapping[str, Tensor],
    target: Mapping[str, Tensor],
    pred_indices: list[int],
    gt_indices: list[int],
    *,
    use_masks: bool,
) -> NDArray[np.float32]:
    """Compute pairwise IoU matrix between selected predictions and targets of one class."""
    pred_idx_tensor = torch.as_tensor(pred_indices, dtype=torch.long, device=pred["boxes"].device)
    gt_idx_tensor = torch.as_tensor(gt_indices, dtype=torch.long, device=target["boxes"].device)
    if use_masks and "masks" in pred and "masks" in target:
        iou_tensor = _compute_mask_iou(pred["masks"][pred_idx_tensor], target["masks"][gt_idx_tensor])
    else:
        pred_boxes = pred["boxes"][pred_idx_tensor].float()
        gt_boxes = target["boxes"][gt_idx_tensor].float().to(device=pred_boxes.device)
        iou_tensor = box_iou(pred_boxes, gt_boxes)
    return cast(NDArray[np.float32], np.asarray(iou_tensor.detach().float().cpu().numpy(), dtype=np.float32))


def match_image_fp_fn(
    pred: Mapping[str, Tensor],
    target: Mapping[str, Tensor],
    *,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    use_masks: bool = False,
) -> ImageFPFNResult:
    """Match predictions against ground truths for one image and split TP, FP, matched GT, and FN.

    Follows COCO greedy highest-score-first per-class matching: predictions below ``conf_threshold`` are ignored,
    each prediction can claim at most one unmatched non-crowd ground-truth box of the same class with
    ``IoU >= iou_threshold``, and unmatched predictions overlapping a same-class crowd region
    (``IoU >= iou_threshold``) are ignored rather than counted as false positives.

    Args:
        pred: Per-image predictions with ``boxes`` ``[N, 4]`` (xyxy), ``scores`` ``[N]``, ``labels`` ``[N]``, and
            optionally ``masks`` ``[N, H, W]``.
        target: Per-image ground truths with ``boxes`` ``[M, 4]`` (xyxy), ``labels`` ``[M]``, and optionally
            ``iscrowd`` ``[M]`` and ``masks`` ``[M, H, W]``.
        conf_threshold: Minimum confidence score for a prediction to be evaluated.
        iou_threshold: Minimum IoU overlap to match a prediction to a ground truth.
        use_masks: When ``True`` and masks are present on both sides, match by mask IoU instead of box IoU.

    Returns:
        An :class:`ImageFPFNResult` containing separated TP, FP, matched GT, and FN arrays.

    Raises:
        ValueError: If ``iscrowd`` does not match the ground-truth label count or thresholds are invalid.

    Examples:
        >>> pred = {
        ...     "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]]),
        ...     "scores": torch.tensor([0.9, 0.8]),
        ...     "labels": torch.tensor([0, 0]),
        ... }
        >>> target = {
        ...     "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
        ...     "labels": torch.tensor([0, 0]),
        ... }
        >>> result = match_image_fp_fn(pred, target, conf_threshold=0.5, iou_threshold=0.5)
        >>> result.has_fp, result.has_fn, len(result.tp_boxes), len(result.fp_boxes), len(result.fn_boxes)
        (True, True, 1, 1, 1)
    """
    validated_conf, validated_iou = validate_fp_fn_thresholds(conf_threshold, iou_threshold)

    pred_boxes_t = pred["boxes"].detach().float().cpu()
    pred_scores_t = pred["scores"].detach().float().cpu()
    pred_labels_t = pred["labels"].detach().to(torch.int64).cpu()

    gt_boxes_t = target["boxes"].detach().float().cpu()
    gt_labels_t = target["labels"].detach().to(torch.int64).cpu()
    raw_crowd = target.get("iscrowd")
    if raw_crowd is None:
        gt_crowd_t = torch.zeros(gt_labels_t.numel(), dtype=torch.bool)
    else:
        gt_crowd_t = raw_crowd.detach().bool().cpu()
        if gt_crowd_t.ndim != 1 or gt_crowd_t.shape[0] != gt_labels_t.numel():
            raise ValueError(
                f"'iscrowd' must be a 1-D tensor with one entry per GT label, got shape "
                f"{tuple(gt_crowd_t.shape)} for {gt_labels_t.numel()} labels."
            )

    pred_boxes_np = np.asarray(pred_boxes_t.numpy(), dtype=np.float32).reshape(-1, 4)
    pred_scores_np = np.asarray(pred_scores_t.numpy(), dtype=np.float32).reshape(-1)
    pred_labels_np = np.asarray(pred_labels_t.numpy(), dtype=np.int64).reshape(-1)

    gt_boxes_np = np.asarray(gt_boxes_t.numpy(), dtype=np.float32).reshape(-1, 4)
    gt_labels_np = np.asarray(gt_labels_t.numpy(), dtype=np.int64).reshape(-1)
    gt_crowd_np = np.asarray(gt_crowd_t.numpy(), dtype=np.bool_).reshape(-1)

    kept_pred_indices = [
        index for index, score in enumerate(pred_scores_np.tolist()) if not math.isnan(score) and score >= validated_conf
    ]

    pred_by_class: dict[int, list[int]] = {}
    for index in kept_pred_indices:
        class_id = int(pred_labels_np[index])
        pred_by_class.setdefault(class_id, []).append(index)

    noncrowd_gt_by_class: dict[int, list[int]] = {}
    crowd_gt_by_class: dict[int, list[int]] = {}
    for index, (class_id_raw, is_crowd) in enumerate(zip(gt_labels_np.tolist(), gt_crowd_np.tolist(), strict=True)):
        class_id = int(class_id_raw)
        if is_crowd:
            crowd_gt_by_class.setdefault(class_id, []).append(index)
        else:
            noncrowd_gt_by_class.setdefault(class_id, []).append(index)

    tp_indices: list[int] = []
    fp_indices: list[int] = []
    matched_gt_indices: list[int] = []
    fn_indices: list[int] = []

    all_classes = sorted(set(pred_by_class) | set(noncrowd_gt_by_class))
    for class_id in all_classes:
        class_pred_indices = pred_by_class.get(class_id, [])
        class_noncrowd_gt = noncrowd_gt_by_class.get(class_id, [])
        class_crowd_gt = crowd_gt_by_class.get(class_id, [])

        if not class_pred_indices:
            fn_indices.extend(class_noncrowd_gt)
            continue

        # Descending score order with stable tie-breaking to match COCO greedy matching.
        class_pred_scores = np.asarray([pred_scores_np[index] for index in class_pred_indices], dtype=np.float32)
        score_order = np.argsort(-class_pred_scores, kind="stable")
        sorted_pred_indices = [class_pred_indices[int(pos)] for pos in score_order]

        combined_gt_indices = class_noncrowd_gt + class_crowd_gt
        if not combined_gt_indices:
            fp_indices.extend(sorted_pred_indices)
            continue

        iou_matrix = _compute_class_iou_matrix(
            pred, target, sorted_pred_indices, combined_gt_indices, use_masks=use_masks
        )
        num_noncrowd = len(class_noncrowd_gt)
        num_crowd = len(class_crowd_gt)
        gt_claimed = np.zeros(num_noncrowd, dtype=np.bool_)

        for row_idx, pred_idx in enumerate(sorted_pred_indices):
            matched_noncrowd = False
            if num_noncrowd > 0:
                noncrowd_ious = iou_matrix[row_idx, :num_noncrowd].copy()
                noncrowd_ious[gt_claimed] = -1.0
                best_col = int(noncrowd_ious.argmax())
                if noncrowd_ious[best_col] >= validated_iou:
                    gt_claimed[best_col] = True
                    tp_indices.append(pred_idx)
                    matched_gt_indices.append(class_noncrowd_gt[best_col])
                    matched_noncrowd = True
            if not matched_noncrowd:
                if num_crowd > 0 and float(iou_matrix[row_idx, num_noncrowd:].max()) >= validated_iou:
                    continue
                fp_indices.append(pred_idx)

        for gt_pos, gt_idx in enumerate(class_noncrowd_gt):
            if not gt_claimed[gt_pos]:
                fn_indices.append(gt_idx)

    # Order predictions by descending score and GTs in original dataset order for clean display.
    tp_indices.sort(key=lambda idx: (-float(pred_scores_np[idx]), idx))
    fp_indices.sort(key=lambda idx: (-float(pred_scores_np[idx]), idx))
    matched_gt_indices.sort()
    fn_indices.sort()

    def _slice_boxes(source: NDArray[np.float32], indices: list[int]) -> NDArray[np.float32]:
        return source[indices].copy() if indices else _EMPTY_BOXES.copy()

    def _slice_labels(source: NDArray[np.int64], indices: list[int]) -> NDArray[np.int64]:
        return source[indices].copy() if indices else _EMPTY_LABELS.copy()

    def _slice_scores(source: NDArray[np.float32], indices: list[int]) -> NDArray[np.float32]:
        return source[indices].copy() if indices else _EMPTY_SCORES.copy()

    return ImageFPFNResult(
        tp_boxes=_slice_boxes(pred_boxes_np, tp_indices),
        tp_labels=_slice_labels(pred_labels_np, tp_indices),
        tp_scores=_slice_scores(pred_scores_np, tp_indices),
        fp_boxes=_slice_boxes(pred_boxes_np, fp_indices),
        fp_labels=_slice_labels(pred_labels_np, fp_indices),
        fp_scores=_slice_scores(pred_scores_np, fp_indices),
        matched_gt_boxes=_slice_boxes(gt_boxes_np, matched_gt_indices),
        matched_gt_labels=_slice_labels(gt_labels_np, matched_gt_indices),
        fn_boxes=_slice_boxes(gt_boxes_np, fn_indices),
        fn_labels=_slice_labels(gt_labels_np, fn_indices),
    )


__all__: list[str] = [
    "ImageFPFNResult",
    "match_image_fp_fn",
    "validate_fp_fn_thresholds",
]
