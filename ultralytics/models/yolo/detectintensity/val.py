# Ultralytics ≡ƒÜÇ AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import DetIntMetrics, box_iou, match_predictions_to_targets


class DetectionIntensityValidator(DetectionValidator):
    """A class extending the DetectionValidator class for validation based on an intensity-aware detection model.

    This validator evaluates bounding-box detection and intensity classification separately.

    Attributes:
        metrics (DetIntMetrics): Detection and intensity metrics calculator.
        iouv (torch.Tensor): IoU thresholds for matching predictions to targets.

    Examples:
        >>> from ultralytics.models.yolo.detectintensity import DetectionIntensityValidator
        >>> args = dict(model="yolo26n-det-intensity.pt", data="data.yaml")
        >>> validator = DetectionIntensityValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None):
        """Initialize the intensity-aware detection validator.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict[str, Any], optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "detect-intensity"
        self.metrics = DetIntMetrics()

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize detection and intensity metrics.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        super().init_metrics(model)
        if self.args.single_cls:
            raise ValueError("single_cls is incompatible with class-specific intensity levels.")
        self.ni = int(self.data["ni"])
        self.metrics.ni = self.ni
        self.metrics.intensity_mask = np.asarray(self.data["intensity_mask"], dtype=bool)

    def get_desc(self) -> str:
        """Return a formatted description of detection and intensity metrics."""
        return ("%22s" + "%11s" * 6 + " " + "%11s" * 3) % (
            "Class",
            "Images",
            "Instances",
            "Box(P", "R", "mAP50", "mAP50-95)",
            "Intensity(P", "R", "F1)",
        )

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Post-process YOLO predictions and retain each detection's intensity level and confidence.

        Args:
            preds (torch.Tensor): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed detection predictions with intensity values.
        """
        outputs = super().postprocess(preds)
        if self.end2end:
            for output in outputs:
                if output["extra"].shape[-1] != 2:
                    raise ValueError("End-to-end intensity predictions must contain level and confidence columns.")
            return outputs

        for output in outputs:
            extra = output["extra"]
            if extra.shape[-1] != self.nc * self.ni:
                raise ValueError("Intensity predictions must contain one ni-wide vector per class.")
            if not len(extra):
                output["extra"] = extra.new_zeros((0, 2))
                continue
            distributions = extra.view(-1, self.nc, self.ni)
            classes = output["cls"].long()
            distributions = distributions[torch.arange(len(classes), device=classes.device), classes]
            confidence, level = distributions.max(dim=1, keepdim=True)
            output["extra"] = torch.cat((level.to(extra.dtype) + 1, confidence), dim=1)
        return outputs

    def _prepare_batch(self, batch: dict[str, torch.Tensor]) -> Iterator[dict[str, torch.Tensor]]:
        """Yield each image's detection targets and aligned intensity labels.

        Args:
            batch (dict[str, torch.Tensor]): Batch data containing images and annotations.

        Returns:
            (Iterator[dict[str, torch.Tensor]]): Prepared targets for each image.
        """
        intensity = batch["intensity"].to(batch["batch_idx"].device)
        for si, prepared in enumerate(super()._prepare_batch(batch)):
            prepared["intensity"] = intensity[batch["batch_idx"] == si].view(-1).long()
            yield prepared

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Return correct prediction matrices for boxes and intensity classes.

        Args:
            preds (dict[str, torch.Tensor]): Prediction data containing boxes, classes, and intensity values.
            batch (dict[str, torch.Tensor]): Ground-truth data containing boxes, classes, and intensity labels.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing box and intensity statistics.
        """
        stats = super()._process_batch(preds, batch)
        true_cls = batch["cls"].view(-1).long()
        pred_cls = preds["cls"].view(-1).long()
        target_levels = batch["intensity"].view(-1).long()
        predicted_levels = preds["extra"][:, 0].long()
        if torch.any((target_levels < 1) | (target_levels > self.ni)) or torch.any(
            (predicted_levels < 1) | (predicted_levels > self.ni)
        ):
            raise ValueError(f"Intensity predictions and labels must be in the range 1..{self.ni}.")
        if len(target_levels) and len(predicted_levels):
            iou = box_iou(batch["bboxes"], preds["bboxes"])
            target_idx, pred_idx = match_predictions_to_targets(pred_cls, true_cls, iou, float(self.iouv[0]))
        else:
            target_idx = torch.empty(0, dtype=torch.long, device=true_cls.device)
            pred_idx = torch.empty(0, dtype=torch.long, device=pred_cls.device)
        target_lvl = (target_levels[target_idx] - 1).cpu()
        pred_lvl = (predicted_levels[pred_idx] - 1).cpu()
        return {
            **stats,
            "tp_i": (pred_lvl == target_lvl).unsqueeze(1).cpu().numpy(),
            "conf_i": preds["extra"][pred_idx, 1].cpu().numpy(),
            "pred_lvl": pred_lvl.cpu().numpy(),
            "target_lvl": target_lvl.cpu().numpy(),
            "int_by_cls": true_cls[target_idx].cpu().numpy(),
        }