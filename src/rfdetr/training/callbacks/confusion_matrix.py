# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Lightning callback for confusion matrix accumulation, logging, and export."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from pytorch_lightning import Callback
from supervision import ConfusionMatrix
from supervision.metrics.core import MetricTarget
from torch import Tensor
from torch.utils.data import DistributedSampler

from rfdetr.evaluation.confusion_matrix import (
    compute_batch_confusion_matrix,
    print_confusion_matrix_table,
    resolve_confusion_matrix_classes,
    save_confusion_matrix_csv,
    save_confusion_matrix_json,
    save_confusion_matrix_plot,
    validate_confusion_matrix_thresholds,
)
from rfdetr.utilities.distributed import is_dist_avail_and_initialized
from rfdetr.utilities.logger import get_logger

logger = get_logger()


class ConfusionMatrixCallback(Callback):
    """Accumulate predictions and targets during validation/test and generate a confusion matrix.

    Designed for :meth:`rfdetr.detr.RFDETR.evaluate` (and compatible with any PTL ``validate``/``test`` loop).
    Accumulates the ``(num_classes + 1, num_classes + 1)`` matrix incrementally per batch in ``int64``, reduces
    counts across DDP ranks at epoch end, exposes the resulting :class:`supervision.ConfusionMatrix` on
    ``self.confusion_matrix``, optionally prints a Rich summary table, and writes ``confusion_matrix.png``,
    ``confusion_matrix.csv``, and ``confusion_matrix.json`` to ``output_dir`` on global rank zero.

    Args:
        output_dir: Directory where ``confusion_matrix.png``, ``confusion_matrix.csv``, and
            ``confusion_matrix.json`` are written when ``save_outputs=True``.
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.
        normalize: Whether terminal display and plot use row-normalized proportions instead of raw counts.
        segmentation: When ``True`` and masks are present, match using mask IoU instead of box IoU.
        save_outputs: Whether to save PNG/CSV/JSON files into ``output_dir``.
        print_table: Whether to print the confusion matrix table to the terminal.
        fallback_class_names: Optional fallback class names if the DataModule exposes none.
        num_classes: Optional fallback class count if neither DataModule nor ``fallback_class_names`` provides names.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path | None = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        normalize: bool = False,
        segmentation: bool = False,
        save_outputs: bool = True,
        print_table: bool = True,
        fallback_class_names: Sequence[str] | None = None,
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        validated_conf, validated_iou = validate_confusion_matrix_thresholds(conf_threshold, iou_threshold)
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._conf_threshold = validated_conf
        self._iou_threshold = validated_iou
        self._normalize = bool(normalize)
        self._segmentation = bool(segmentation)
        self._save_outputs = bool(save_outputs)
        self._print_table = bool(print_table)
        self._fallback_class_names = list(fallback_class_names) if fallback_class_names is not None else None
        self._num_classes = (
            int(num_classes)
            if isinstance(num_classes, numbers.Integral) and not isinstance(num_classes, bool)
            else None
        )

        self._keypoint_mode: bool = False
        self._use_masks: bool = self._segmentation
        self._saw_masks: bool = False
        self._classes: list[str] = []
        self._id_to_index: dict[int, int] = {}
        self._matrix: NDArray[np.int64] = np.zeros((1, 1), dtype=np.int64)
        self._eval_padding: dict[int, tuple[int, int, int]] = {}
        self._eval_samples_seen: dict[int, int] = {}

        self.confusion_matrix: ConfusionMatrix | None = None
        self.saved_paths: dict[str, Path] = {}

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Configure task-specific flags from ``pl_module.model_config``."""
        model_config = getattr(pl_module, "model_config", None)
        use_keypoints = getattr(model_config, "use_grouppose_keypoints", False) if model_config is not None else False
        self._keypoint_mode = use_keypoints is True
        self._use_masks = self._segmentation and not self._keypoint_mode
        if self._num_classes is None and model_config is not None:
            model_num_classes = getattr(model_config, "num_classes", None)
            if isinstance(model_num_classes, numbers.Integral) and not isinstance(model_num_classes, bool):
                self._num_classes = int(model_num_classes)

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve class names for validation runs."""
        self._resolve_class_mapping(trainer, split="val")

    def on_test_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve class names for test runs."""
        self._resolve_class_mapping(trainer, split="test")

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset accumulator and sampler padding state before validation."""
        self._reset_epoch_state(getattr(trainer, "val_dataloaders", None))

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset accumulator and sampler padding state before test."""
        self._reset_epoch_state(getattr(trainer, "test_dataloaders", None))

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate confusion matrix counts for one validation batch."""
        self._accumulate_batch(pl_module, outputs, dataloader_idx)

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate confusion matrix counts for one test batch."""
        self._accumulate_batch(pl_module, outputs, dataloader_idx)

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize, print, and export the validation confusion matrix."""
        self._finalize_epoch(trainer, pl_module, split="val")

    def on_test_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize, print, and export the test confusion matrix."""
        self._finalize_epoch(trainer, pl_module, split="test")

    def _reset_epoch_state(self, dataloaders: Any) -> None:
        """Reset per-epoch matrix buffer and DistributedSampler padding trackers."""
        matrix_size = len(self._classes) + 1
        self._matrix = np.zeros((matrix_size, matrix_size), dtype=np.int64)
        self._saw_masks = False
        self.confusion_matrix = None
        self.saved_paths = {}
        self._reset_padding_filter(dataloaders)

    def _resolve_class_mapping(self, trainer: Any, *, split: str) -> None:
        """Resolve ``category_id -> name`` from the DataModule, prioritizing the active split."""
        cat_id_to_name: dict[int, str] = {}
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is not None:
            split_attrs = (
                ("_dataset_test", "_dataset_val", "_dataset_train")
                if split == "test"
                else ("_dataset_val", "_dataset_test", "_dataset_train")
            )
            for attr in split_attrs:
                dataset = getattr(datamodule, attr, None)
                if dataset is None:
                    continue
                coco = getattr(dataset, "coco", None)
                if coco is not None and hasattr(coco, "cats"):
                    label2cat = getattr(dataset, "label2cat", None)
                    if label2cat is None:
                        label2cat = getattr(coco, "label2cat", None)
                    if isinstance(label2cat, dict) and label2cat:
                        cat_id_to_name = {
                            int(label): str(coco.cats[cat_id]["name"])
                            for label, cat_id in label2cat.items()
                            if cat_id in coco.cats
                        }
                    else:
                        cat_id_to_name = {int(key): str(val["name"]) for key, val in coco.cats.items()}
                    break
            if not cat_id_to_name:
                dm_names = getattr(datamodule, "class_names", None)
                if dm_names:
                    cat_id_to_name = {index: str(name) for index, name in enumerate(dm_names)}

        if not cat_id_to_name and self._fallback_class_names is not None:
            cat_id_to_name = {index: str(name) for index, name in enumerate(self._fallback_class_names)}

        self._classes, self._id_to_index = resolve_confusion_matrix_classes(
            cat_id_to_name,
            num_classes=self._num_classes,
        )

    def _reset_padding_filter(self, dataloaders: Any) -> None:
        """Mirror ``COCOEvalCallback._reset_padding_filter`` so DDP padding repeats are skipped."""
        self._eval_samples_seen = {}
        self._eval_padding = {}
        loaders = dataloaders if isinstance(dataloaders, (list, tuple)) else [dataloaders]
        for dataloader_idx, loader in enumerate(loaders):
            sampler = getattr(loader, "sampler", None)
            if not isinstance(sampler, DistributedSampler) or sampler.shuffle or sampler.drop_last:
                continue
            dataset_len = len(sampler.dataset)  # type: ignore[arg-type]
            if sampler.total_size > dataset_len:
                self._eval_padding[dataloader_idx] = (sampler.rank, sampler.num_replicas, dataset_len)

    def _next_real_sample_mask(self, count: int, dataloader_idx: int) -> list[bool]:
        """Return whether each of the next ``count`` samples is a real sample rather than DDP padding."""
        first = self._eval_samples_seen.get(dataloader_idx, 0)
        self._eval_samples_seen[dataloader_idx] = first + count
        padding = self._eval_padding.get(dataloader_idx)
        if padding is None:
            return [True] * count
        rank, num_replicas, dataset_len = padding
        return [rank + (first + offset) * num_replicas < dataset_len for offset in range(count)]

    @staticmethod
    def _sync_xla_metric_inputs(pl_module: Any) -> None:
        """Materialize lazy XLA tensors once before host transfers."""
        if getattr(getattr(pl_module, "device", None), "type", None) != "xla":
            return
        import torch_xla  # type: ignore[import-not-found]

        torch_xla.sync(wait=True)

    def _accumulate_batch(
        self,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        dataloader_idx: int,
    ) -> None:
        """Update the running matrix with one evaluation batch."""
        if not isinstance(outputs, Mapping) or "results" not in outputs or "targets" not in outputs:
            return
        batch_targets = outputs["targets"]
        keep = self._next_real_sample_mask(len(batch_targets), dataloader_idx)
        if not all(keep):
            results = [item for item, real in zip(outputs["results"], keep) if real]
            targets = [item for item, real in zip(batch_targets, keep) if real]
        else:
            results = list(outputs["results"])
            targets = list(batch_targets)

        if not results:
            return

        self._sync_xla_metric_inputs(pl_module)
        if self._use_masks and any("masks" in pred and "masks" in target for pred, target in zip(results, targets)):
            self._saw_masks = True

        batch_matrix = compute_batch_confusion_matrix(
            results,
            targets,
            classes=self._classes,
            id_to_index=self._id_to_index,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            use_masks=self._use_masks,
        )
        self._matrix += batch_matrix.astype(np.int64)

    def _finalize_epoch(self, trainer: Any, pl_module: Any, *, split: str) -> None:
        """Reduce distributed matrix counts, store ``ConfusionMatrix``, print table, and write output files."""
        if is_dist_avail_and_initialized():
            matrix_tensor = torch.as_tensor(
                self._matrix,
                dtype=torch.int64,
                device=getattr(pl_module, "device", "cpu"),
            )
            dist.all_reduce(matrix_tensor, op=dist.ReduceOp.SUM)
            self._matrix = matrix_tensor.cpu().numpy()

        metric_target = MetricTarget.MASKS if self._saw_masks else MetricTarget.BOXES
        confusion_matrix = ConfusionMatrix(
            matrix=self._matrix.astype(np.int32),
            classes=list(self._classes),
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            metric_target=metric_target,
        )
        self.confusion_matrix = confusion_matrix

        if not getattr(trainer, "is_global_zero", True):
            return

        if self._print_table:
            print_confusion_matrix_table(
                confusion_matrix,
                trainer=trainer,
                normalize=self._normalize,
                split=split,
            )

        if self._save_outputs and self._output_dir is not None:
            saved: dict[str, Path] = {}
            saved["csv"] = save_confusion_matrix_csv(confusion_matrix, self._output_dir / "confusion_matrix.csv")
            saved["json"] = save_confusion_matrix_json(
                confusion_matrix,
                self._output_dir / "confusion_matrix.json",
                normalize=self._normalize,
            )
            plot_title = (
                f"{split.capitalize()} Confusion Matrix "
                f"(conf>={self._conf_threshold:.2f}, iou>{self._iou_threshold:.2f})"
            )
            plot_path = save_confusion_matrix_plot(
                confusion_matrix,
                self._output_dir / "confusion_matrix.png",
                normalize=self._normalize,
                title=plot_title,
            )
            if plot_path is not None:
                saved["png"] = plot_path
            self.saved_paths = saved
            logger.info(
                "Saved confusion matrix outputs to %s (%s).",
                self._output_dir,
                ", ".join(path.name for path in saved.values()),
            )
