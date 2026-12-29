# Ultralytics ≡ƒÜÇ AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import SegmentIntMetrics, box_iou, match_predictions_to_targets


class SegmentationIntensityValidator(SegmentationValidator):
    """A class extending the SegmentationValidator class for validation based on a segmentation-intensity model.

    This validator evaluates bounding-box detection, mask segmentation, and intensity classification separately.

    Attributes:
        process (callable): Function to process masks based on save_json and save_txt flags.
        metrics (SegmentIntMetrics): Segmentation and intensity metrics calculator.

    Examples:
        >>> from ultralytics.models.yolo.segmentintensity import SegmentationIntensityValidator
        >>> args = dict(model="yolo26n-seg-intensity.pt", data="data.yaml")
        >>> validator = SegmentationIntensityValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize the segmentation-intensity validator.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict[str, Any], optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "segment-intensity"
        self.metrics = SegmentIntMetrics()

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize segmentation and intensity metrics.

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
        """Return a formatted description of box, mask, and intensity metrics."""
        return ("%22s" + "%11s" * 10 + " " + "%11s" * 3) % (
            "Class",
            "Images",
            "Instances",
            "Box(P", "R", "mAP50", "mAP50-95)",
            "Mask(P", "R", "mAP50", "mAP50-95)",
            "Intensity(P", "R", "F1)",
        )

    def postprocess(self, preds):
        """Post-process YOLO predictions and return output detections with masks and intensity levels.

        Args:
            preds (list[torch.Tensor]): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed detection predictions with masks and intensity values.
        """
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        raw_preds = preds[0][0] if isinstance(preds[0], tuple) else preds[0]
        outputs = super(SegmentationValidator, self).postprocess(raw_preds)
        nm = proto.shape[1]
        imgsz = [4 * x for x in proto.shape[2:]]
        for i, pred in enumerate(outputs):
            extra = pred.pop("extra")
            if self.end2end:
                if extra.shape[-1] != 2 + nm:
                    raise ValueError("End-to-end segmentation intensity output has an unexpected shape.")
                pred["intensity"] = extra[:, 0].long()
                pred["intensity_prob"] = extra[:, 1]
                coefficients = extra[:, 2:]
            else:
                if extra.shape[-1] != self.nc * self.ni + nm:
                    raise ValueError("Segmentation intensity output has an unexpected number of channels.")
                distributions = extra[:, : self.nc * self.ni].view(-1, self.nc, self.ni)
                classes = pred["cls"].long()
                distributions = distributions[torch.arange(len(classes), device=classes.device), classes]
                pred["intensity_prob"], levels = distributions.max(dim=1)
                pred["intensity"] = levels + 1
                coefficients = extra[:, self.nc * self.ni :]
            pred["masks"] = self.process(proto[i], coefficients, pred["bboxes"], shape=imgsz)
        return outputs

    def _prepare_batch(self, batch: dict) -> Iterator[dict]:
        """Yield each image's segmentation targets and aligned intensity labels.

        Args:
            batch (dict): Batch data containing images and annotations.

        Returns:
            (Iterator[dict]): Prepared targets for each image.
        """
        intensity = batch["intensity"].to(batch["batch_idx"].device)
        for si, prepared in enumerate(super()._prepare_batch(batch)):
            prepared["intensity"] = intensity[batch["batch_idx"] == si].view(-1).long()
            yield prepared

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict) -> dict[str, np.ndarray]:
        """Return correct prediction matrices for boxes, masks, and intensity classes.

        Args:
            preds (dict[str, torch.Tensor]): Prediction data containing boxes, masks, classes, and intensity values.
            batch (dict): Ground-truth data containing boxes, masks, classes, and intensity labels.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing box, mask, and intensity statistics.
        """
        stats = super()._process_batch(preds, batch)
        true_cls = batch["cls"].view(-1).long()
        pred_cls = preds["cls"].view(-1).long()
        target_levels = batch["intensity"].view(-1).long()
        predicted_levels = preds["intensity"].view(-1).long()
        if torch.any((target_levels < 1) | (target_levels > self.ni)) or torch.any(
            (predicted_levels < 1) | (predicted_levels > self.ni)
        ):
            raise ValueError(f"Intensity targets and predictions must be in the range 1..{self.ni}.")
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
            "conf_i": preds["intensity_prob"][pred_idx].cpu().numpy(),
            "pred_lvl": pred_lvl.cpu().numpy(),
            "target_lvl": target_lvl.cpu().numpy(),
            "int_by_cls": true_cls[target_idx].cpu().numpy(),
        }
