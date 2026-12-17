# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Lightning callback for saving side-by-side FP and FN comparison images during evaluation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
from PIL import Image
from pytorch_lightning import Callback
from torch import Tensor
from torch.utils.data import DistributedSampler

from rfdetr.datasets.coco import CrowdRegion, convert_coco_poly_to_mask, crowd_regions_from_coco
from rfdetr.datasets.io_utils import decode_pil_image
from rfdetr.datasets.save_grids import denormalize_for_display
from rfdetr.evaluation.fp_fn import match_image_fp_fn, validate_fp_fn_thresholds
from rfdetr.evaluation.matching import resize_masks_nearest
from rfdetr.training.callbacks.coco_eval import _SPLIT_DATASET_ATTRS, _split_coco_api
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from rfdetr.utilities.distributed import all_gather, is_dist_avail_and_initialized
from rfdetr.utilities.logger import get_logger
from rfdetr.visualize.fp_fn import save_fp_fn_comparison

logger = get_logger()


def _upload_debug_samples_to_clearml(
    fp_paths: Sequence[Path],
    fn_paths: Sequence[Path],
    *,
    split: str,
    clearml_upload: bool | None,
    project_name: str | None,
    task_name: str | None,
) -> int:
    """Upload saved FP/FN comparison images to ClearML Debug Samples when enabled or active.

    Args:
        fp_paths: Saved false-positive comparison PNG paths.
        fn_paths: Saved false-negative comparison PNG paths.
        split: Evaluated dataset split name (e.g. ``"val"`` or ``"test"``).
        clearml_upload: ``True`` to initialize a ClearML task if none is active, ``False`` to disable upload even
            when a task is active, or ``None`` (auto) to upload only when ``Task.current_task()`` is already active.
        project_name: ClearML project name used when initializing a new task (defaults to ``"rfdetr"``).
        task_name: ClearML task name used when initializing a new task (defaults to ``f"evaluate-{split}"``).

    Returns:
        Number of debug sample images reported to ClearML.
    """
    if clearml_upload is False:
        return 0
    if not fp_paths and not fn_paths and clearml_upload is None:
        return 0

    try:
        from clearml import Task
    except ImportError as exc:
        if clearml_upload is True:
            logger.warning("ClearML debug sample upload disabled: %s. Install with: pip install clearml", exc)
        return 0

    active_task = Task.current_task()
    created_task = None
    if active_task is None:
        if clearml_upload is not True:
            return 0
        try:
            created_task = Task.init(
                project_name=project_name or "rfdetr",
                task_name=task_name or f"evaluate-{split}",
                task_type=Task.TaskTypes.testing,
            )
            active_task = created_task
        except Exception as exc:
            logger.warning("Failed to initialize ClearML task for FP/FN debug samples: %s", exc)
            return 0

    uploaded = 0
    try:
        clearml_logger = active_task.get_logger()
        for title, paths in (("false_positive", fp_paths), ("false_negative", fn_paths)):
            for image_path in paths:
                if not image_path.is_file():
                    continue
                clearml_logger.report_image(
                    title=title,
                    series=image_path.stem,
                    iteration=0,
                    local_path=str(image_path),
                    max_image_history=-1,
                    delete_after_upload=False,
                )
                uploaded += 1
        clearml_logger.flush(wait=True)
    except Exception as exc:
        logger.warning("Failed to upload FP/FN debug samples to ClearML: %s", exc)
    finally:
        if created_task is not None:
            try:
                created_task.close()
            except Exception as exc:
                logger.warning("Failed to close ClearML evaluation task cleanly: %s", exc)
    return uploaded


def _sanitize_stem(raw_name: str) -> str:
    """Turn an image path or stem into a safe single-component filename stem."""
    stem = Path(raw_name).stem.replace("/", "_").replace("\\", "_").strip()
    return stem or "image"


class FPFNVisualizationCallback(Callback):
    """Save side-by-side Ground Truth vs Prediction visualizations for FP and FN samples.

    For each evaluated sample that contains at least one false positive (above ``conf_threshold``) or false negative,
    writes a side-by-side comparison PNG into ``output_dir/false_positive`` and/or ``output_dir/false_negative``:

    - ``false_positive/``: left panel is Ground Truth; right panel is Prediction with FP boxes highlighted in red.
    - ``false_negative/``: left panel is Ground Truth with FN boxes highlighted in orange; right panel is Prediction.

    Args:
        output_dir: Root evaluation output directory. ``false_positive/`` and ``false_negative/`` subdirectories are
            created beneath it.
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.
        segmentation: When ``True`` and masks are available, match using mask IoU instead of box IoU.
        fallback_class_names: Optional fallback class names when the DataModule exposes none.
        clearml_upload: ClearML debug-sample upload policy: ``True`` uploads (initializing a ClearML task if none is
            active), ``False`` disables ClearML upload, and ``None`` (default) uploads automatically when an active
            ``clearml.Task.current_task()`` exists.
        clearml_project: ClearML project name when initializing a new task.
        clearml_task_name: ClearML task name when initializing a new task.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        segmentation: bool = False,
        fallback_class_names: Sequence[str] | None = None,
        clearml_upload: bool | None = None,
        clearml_project: str | None = None,
        clearml_task_name: str | None = None,
    ) -> None:
        super().__init__()
        validated_conf, validated_iou = validate_fp_fn_thresholds(conf_threshold, iou_threshold)
        self._output_dir = Path(output_dir)
        self._conf_threshold = validated_conf
        self._iou_threshold = validated_iou
        self._segmentation = bool(segmentation)
        self._fallback_class_names = list(fallback_class_names) if fallback_class_names is not None else None
        self._clearml_upload = clearml_upload
        self._clearml_project = clearml_project
        self._clearml_task_name = clearml_task_name

        self._use_segm_matching: bool = self._segmentation
        self._cat_id_to_name: dict[int, str] = {}
        self._crowd_regions: dict[str, dict[int, list[CrowdRegion]]] = {}
        self._eval_padding: dict[int, tuple[int, int, int]] = {}
        self._eval_samples_seen: dict[int, int] = {}
        self._split_dataset: Any = None
        self._image_paths_by_id: dict[int, Path] = {}
        self._output_stems_by_id: dict[int, str] = {}
        self._used_stems: set[str] = set()
        self._sample_counter: int = 0
        self._saved_fp_paths: list[Path] = []
        self._saved_fn_paths: list[Path] = []

        self.fp_count: int = 0
        self.fn_count: int = 0
        self.uploaded_clearml_count: int = 0

    @property
    def fp_dir(self) -> Path:
        """Directory where false-positive comparison images are saved."""
        return self._output_dir / "false_positive"

    @property
    def fn_dir(self) -> Path:
        """Directory where false-negative comparison images are saved."""
        return self._output_dir / "false_negative"

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Configure task-specific flags from ``pl_module.model_config``."""
        del trainer, stage
        model_config = getattr(pl_module, "model_config", None)
        use_keypoints = getattr(model_config, "use_grouppose_keypoints", False) if model_config is not None else False
        self._use_segm_matching = self._segmentation and not (use_keypoints is True)
        self._crowd_regions = {}

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        """Prepare class names and image path lookups for validation."""
        del pl_module
        self._prepare_split_metadata(trainer, split="val")

    def on_test_start(self, trainer: Any, pl_module: Any) -> None:
        """Prepare class names and image path lookups for test."""
        del pl_module
        self._prepare_split_metadata(trainer, split="test")

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset per-epoch counters and sampler padding trackers before validation."""
        del pl_module
        self._reset_epoch_state(getattr(trainer, "val_dataloaders", None))

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset per-epoch counters and sampler padding trackers before test."""
        del pl_module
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
        """Match predictions and targets for one validation batch and write FP/FN images."""
        del batch_idx
        if getattr(trainer, "sanity_checking", False):
            return
        self._process_batch(trainer, pl_module, outputs, batch, dataloader_idx, split="val")

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Match predictions and targets for one test batch and write FP/FN images."""
        del batch_idx
        self._process_batch(trainer, pl_module, outputs, batch, dataloader_idx, split="test")

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Summarize saved validation FP/FN images."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._finalize_epoch(trainer, pl_module, split="val")

    def on_test_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Summarize saved test FP/FN images."""
        self._finalize_epoch(trainer, pl_module, split="test")

    def _reset_epoch_state(self, dataloaders: Any) -> None:
        """Reset per-epoch counters and DistributedSampler padding trackers."""
        self.fp_count = 0
        self.fn_count = 0
        self.uploaded_clearml_count = 0
        self._sample_counter = 0
        self._used_stems = set()
        self._saved_fp_paths = []
        self._saved_fn_paths = []
        self._reset_padding_filter(dataloaders)

    def _prepare_split_metadata(self, trainer: Any, *, split: Literal["val", "test"]) -> None:
        """Resolve dataset split, class name mapping, and COCO image file paths."""
        datamodule = getattr(trainer, "datamodule", None)
        dataset = None
        if datamodule is not None:
            attrs = _SPLIT_DATASET_ATTRS.get(split, ("_dataset_val", "_dataset_test", "_dataset_train"))
            for attr in attrs:
                candidate = getattr(datamodule, attr, None)
                if candidate is not None:
                    dataset = candidate
                    break
        self._split_dataset = dataset
        self._cat_id_to_name = self._resolve_class_mapping(datamodule, dataset)
        self._image_paths_by_id, self._output_stems_by_id = self._index_dataset_images(dataset)

    def _resolve_class_mapping(self, datamodule: Any, dataset: Any) -> dict[int, str]:
        """Resolve ``label_or_category_id -> class_name`` from dataset COCO metadata or fallbacks."""
        if dataset is not None:
            coco = getattr(dataset, "coco", None)
            if coco is not None and hasattr(coco, "cats"):
                label2cat = getattr(dataset, "label2cat", None)
                if label2cat is None:
                    label2cat = getattr(coco, "label2cat", None)
                if isinstance(label2cat, dict) and label2cat:
                    return {
                        int(label): str(coco.cats[cat_id]["name"])
                        for label, cat_id in label2cat.items()
                        if cat_id in coco.cats
                    }
                return {int(key): str(val["name"]) for key, val in coco.cats.items()}

        if datamodule is not None:
            dm_names = getattr(datamodule, "class_names", None)
            if dm_names:
                return {index: str(name) for index, name in enumerate(dm_names)}

        if self._fallback_class_names is not None:
            return {index: str(name) for index, name in enumerate(self._fallback_class_names)}

        return {}

    @staticmethod
    def _index_dataset_images(dataset: Any) -> tuple[dict[int, Path], dict[int, str]]:
        """Build ``image_id -> Path`` and collision-free output stem mappings from the dataset."""
        if dataset is None:
            return {}, {}
        coco = getattr(dataset, "coco", None)
        imgs = getattr(coco, "imgs", None) if coco is not None else None
        if not isinstance(imgs, Mapping):
            return {}, {}

        root = getattr(dataset, "root", None)
        raw_stems: dict[int, str] = {}
        paths_by_id: dict[int, Path] = {}
        for raw_img_id, img_info in imgs.items():
            img_id = int(raw_img_id)
            file_name = str(img_info.get("file_name", "")) if isinstance(img_info, Mapping) else ""
            if file_name:
                raw_stems[img_id] = _sanitize_stem(file_name)
                candidate = Path(file_name)
                if not candidate.is_file() and root is not None:
                    candidate = Path(root) / file_name
                paths_by_id[img_id] = candidate
            else:
                raw_stems[img_id] = f"image_{img_id}"

        stem_counts = Counter(raw_stems.values())
        stems_by_id = {
            img_id: stem if stem_counts[stem] == 1 else f"{stem}_{img_id}" for img_id, stem in raw_stems.items()
        }
        return paths_by_id, stems_by_id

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
        """Return whether each of the next ``count`` samples is a real image rather than DDP padding."""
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

    def _get_crowd_regions(self, trainer: Any, split: str) -> dict[int, list[CrowdRegion]]:
        """Resolve crowd regions for ``split`` on first use."""
        if split not in self._crowd_regions:
            coco_api = _split_coco_api(trainer, split)
            self._crowd_regions[split] = crowd_regions_from_coco(coco_api) if coco_api is not None else {}
        return self._crowd_regions[split]

    @staticmethod
    def _convert_preds(preds: Sequence[Mapping[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Squeeze 4-D ``[K, 1, H, W]`` masks to ``[K, H, W]`` when present."""
        out: list[dict[str, Tensor]] = []
        for pred in preds:
            entry = dict(pred)
            if "masks" in entry and entry["masks"].ndim == 4 and entry["masks"].shape[1] == 1:
                entry["masks"] = entry["masks"].squeeze(1)
            out.append(entry)
        return out

    @staticmethod
    def _convert_targets(
        targets: Sequence[Mapping[str, Tensor]],
        preds: Sequence[Mapping[str, Tensor]] | None,
        *,
        crowd_regions: Mapping[int, Sequence[CrowdRegion]],
        use_segm: bool,
    ) -> list[dict[str, Tensor]]:
        """Convert normalized CxCyWH targets to original-pixel xyxy boxes and append crowd rows."""
        out: list[dict[str, Tensor]] = []
        for index, target in enumerate(targets):
            orig_size = target["orig_size"].detach().cpu().tolist()
            height, width = int(orig_size[0]), int(orig_size[1])
            scale = target["boxes"].new_tensor([width, height, width, height])
            boxes = box_cxcywh_to_xyxy(target["boxes"]) * scale
            labels = target["labels"]

            image_id_tensor = target.get("image_id")
            image_id = int(image_id_tensor.reshape(-1)[0].item()) if image_id_tensor is not None else None
            regions = crowd_regions.get(image_id, ()) if image_id is not None and crowd_regions else ()
            if regions:
                boxes = torch.cat([boxes, boxes.new_tensor([region.box for region in regions])])
                labels = torch.cat([labels, labels.new_tensor([region.label for region in regions])])

            entry: dict[str, Tensor] = {"boxes": boxes, "labels": labels}
            if use_segm and "masks" in target:
                mask_size = (height, width)
                if preds is not None and "masks" in preds[index]:
                    pred_mask_shape = preds[index]["masks"].shape
                    mask_size = (int(pred_mask_shape[-2]), int(pred_mask_shape[-1]))
                masks = resize_masks_nearest(target["masks"].bool(), mask_size)
                if regions:
                    crowd_masks = convert_coco_poly_to_mask(
                        [region.segmentation for region in regions], height, width
                    )
                    crowd_masks = resize_masks_nearest(crowd_masks.bool(), mask_size).to(masks.device)
                    masks = torch.cat([masks, crowd_masks])
                entry["masks"] = masks
            if regions:
                iscrowd = target["iscrowd"] if "iscrowd" in target else torch.zeros_like(target["labels"])
                entry["iscrowd"] = torch.cat([iscrowd, iscrowd.new_ones(len(regions))])
            elif "iscrowd" in target:
                entry["iscrowd"] = target["iscrowd"]
            out.append(entry)
        return out

    def _load_sample_image(
        self,
        *,
        image_id: int | None,
        raw_target: Mapping[str, Tensor],
        image_tensor: Tensor | None,
    ) -> Image.Image | None:
        """Load the original upright RGB image from disk, or fall back to denormalizing ``image_tensor``."""
        orig_size = raw_target["orig_size"].detach().cpu().tolist()
        orig_height, orig_width = int(orig_size[0]), int(orig_size[1])

        if image_id is not None and image_id in self._image_paths_by_id:
            image_path = self._image_paths_by_id[image_id]
            if image_path.is_file():
                try:
                    decoded, _ = decode_pil_image(
                        image_path,
                        draft_size=None,
                        max_image_pixels=None,
                        num_channels=3,
                    )
                    if decoded.size != (orig_width, orig_height) and orig_width > 0 and orig_height > 0:
                        decoded = decoded.resize((orig_width, orig_height), Image.Resampling.BILINEAR)
                    return decoded
                except Exception as exc:
                    logger.debug("Could not decode %s directly (%s); falling back to batch tensor.", image_path, exc)

        if image_tensor is None:
            return None

        resized_size = raw_target.get("size")
        if resized_size is not None:
            resized_vals = resized_size.detach().cpu().tolist()
            resized_h, resized_w = int(resized_vals[0]), int(resized_vals[1])
            cropped = image_tensor[:, :resized_h, :resized_w]
        else:
            cropped = image_tensor
        pil_image = Image.fromarray(denormalize_for_display(cropped))
        if pil_image.size != (orig_width, orig_height) and orig_width > 0 and orig_height > 0:
            pil_image = pil_image.resize((orig_width, orig_height), Image.Resampling.BILINEAR)
        return pil_image

    def _resolve_output_stem(self, image_id: int | None) -> str:
        """Return a unique filename stem for one sample within the current evaluation run."""
        if image_id is not None and image_id in self._output_stems_by_id:
            candidate = self._output_stems_by_id[image_id]
        elif image_id is not None:
            candidate = f"image_{image_id}"
        else:
            candidate = f"sample_{self._sample_counter}"
        self._sample_counter += 1

        if candidate not in self._used_stems:
            self._used_stems.add(candidate)
            return candidate
        rank = dist.get_rank() if is_dist_avail_and_initialized() else 0
        unique = f"{candidate}_r{rank}_{self._sample_counter}"
        self._used_stems.add(unique)
        return unique

    def _process_batch(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        dataloader_idx: int,
        *,
        split: str,
    ) -> None:
        """Evaluate FP/FN per real sample in the batch and write side-by-side images for errors."""
        if not isinstance(outputs, Mapping) or "results" not in outputs or "targets" not in outputs:
            return
        raw_targets = outputs["targets"]
        raw_results = outputs["results"]
        keep = self._next_real_sample_mask(len(raw_targets), dataloader_idx)

        batch_tensors: Tensor | None = None
        if isinstance(batch, (tuple, list)) and len(batch) >= 1 and hasattr(batch[0], "tensors"):
            batch_tensors = batch[0].tensors

        if not all(keep):
            filtered_results = [item for item, real in zip(raw_results, keep) if real]
            filtered_targets = [item for item, real in zip(raw_targets, keep) if real]
            sample_tensors: list[Tensor | None] = (
                [batch_tensors[idx] for idx, real in enumerate(keep) if real]
                if batch_tensors is not None
                else [None] * len(filtered_targets)
            )
        else:
            filtered_results = list(raw_results)
            filtered_targets = list(raw_targets)
            sample_tensors = (
                [batch_tensors[idx] for idx in range(len(filtered_targets))]
                if batch_tensors is not None
                else [None] * len(filtered_targets)
            )

        if not filtered_targets:
            return

        self._sync_xla_metric_inputs(pl_module)
        preds = self._convert_preds(filtered_results)
        crowd_regions = self._get_crowd_regions(trainer, split)
        targets = self._convert_targets(
            filtered_targets,
            preds if self._use_segm_matching else None,
            crowd_regions=crowd_regions,
            use_segm=self._use_segm_matching,
        )

        for pred, target, raw_target, image_tensor in zip(
            preds, targets, filtered_targets, sample_tensors, strict=True
        ):
            result = match_image_fp_fn(
                pred,
                target,
                conf_threshold=self._conf_threshold,
                iou_threshold=self._iou_threshold,
                use_masks=self._use_segm_matching,
            )
            if not result.has_fp and not result.has_fn:
                continue

            image_id_tensor = raw_target.get("image_id")
            image_id = int(image_id_tensor.reshape(-1)[0].item()) if image_id_tensor is not None else None
            pil_image = self._load_sample_image(
                image_id=image_id,
                raw_target=raw_target,
                image_tensor=image_tensor,
            )
            if pil_image is None:
                continue

            stem = self._resolve_output_stem(image_id)
            if result.has_fp:
                saved_fp = save_fp_fn_comparison(
                    pil_image,
                    result,
                    self.fp_dir / f"{stem}.png",
                    mode="fp",
                    class_id_to_name=self._cat_id_to_name,
                    conf_threshold=self._conf_threshold,
                    iou_threshold=self._iou_threshold,
                    image_name=stem,
                )
                self._saved_fp_paths.append(saved_fp)
                self.fp_count += 1
            if result.has_fn:
                saved_fn = save_fp_fn_comparison(
                    pil_image,
                    result,
                    self.fn_dir / f"{stem}.png",
                    mode="fn",
                    class_id_to_name=self._cat_id_to_name,
                    conf_threshold=self._conf_threshold,
                    iou_threshold=self._iou_threshold,
                    image_name=stem,
                )
                self._saved_fn_paths.append(saved_fn)
                self.fn_count += 1

    def _finalize_epoch(self, trainer: Any, pl_module: Any, *, split: str) -> None:
        """Reduce per-rank FP/FN counts across DDP, log summary, and upload debug samples to ClearML."""
        total_fp = self.fp_count
        total_fn = self.fn_count
        all_fp_paths = list(self._saved_fp_paths)
        all_fn_paths = list(self._saved_fn_paths)
        if is_dist_avail_and_initialized():
            counts = torch.tensor([total_fp, total_fn], dtype=torch.int64, device=getattr(pl_module, "device", "cpu"))
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            total_fp = int(counts[0].item())
            total_fn = int(counts[1].item())
            gathered_paths = all_gather(([str(path) for path in all_fp_paths], [str(path) for path in all_fn_paths]))
            if getattr(trainer, "is_global_zero", True):
                all_fp_paths = sorted({Path(item) for rank_fp, _ in gathered_paths for item in rank_fp})
                all_fn_paths = sorted({Path(item) for _, rank_fn in gathered_paths for item in rank_fn})
        else:
            all_fp_paths = sorted(all_fp_paths)
            all_fn_paths = sorted(all_fn_paths)

        if not getattr(trainer, "is_global_zero", True):
            return

        self.fp_dir.mkdir(parents=True, exist_ok=True)
        self.fn_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "%s FP/FN visualizations saved under %s (FP images: %d -> %s, FN images: %d -> %s; conf>=%.2f, iou>=%.2f).",
            split.capitalize(),
            self._output_dir,
            total_fp,
            self.fp_dir,
            total_fn,
            self.fn_dir,
            self._conf_threshold,
            self._iou_threshold,
        )
        uploaded = _upload_debug_samples_to_clearml(
            all_fp_paths,
            all_fn_paths,
            split=split,
            clearml_upload=self._clearml_upload,
            project_name=self._clearml_project,
            task_name=self._clearml_task_name,
        )
        self.uploaded_clearml_count = uploaded
        if uploaded > 0:
            logger.info("Uploaded %d FP/FN debug sample image(s) to ClearML.", uploaded)


__all__: list[str] = ["FPFNVisualizationCallback"]
