# Ultralytics ≡ƒÜÇ AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import torch

from ultralytics.models import yolo
from ultralytics.nn.tasks import SegmentationIntensityModel
from ultralytics.utils import DEFAULT_CFG, RANK
from ultralytics.utils.torch_utils import unwrap_model


class SegmentationIntensityTrainer(yolo.segment.SegmentationTrainer):
    """A class extending the SegmentationTrainer class for intensity-aware segmentation model training.

    This trainer specializes in training YOLO instance segmentation models with a class-conditional intensity level
    for each object.

    Attributes:
        loss_names (tuple[str]): Names of the loss components used during training.

    Examples:
        >>> from ultralytics.models.yolo.segmentintensity import SegmentationIntensityTrainer
        >>> args = dict(model="yolo26n-seg-intensity.yaml", data="data.yaml", epochs=3)
        >>> trainer = SegmentationIntensityTrainer(overrides=args)
        >>> trainer.train()
    """

    task = "segment-intensity"

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None):
        """Initialize a SegmentationIntensityTrainer object.

        Args:
            cfg (dict): Configuration dictionary with default training settings.
            overrides (dict, optional): Dictionary of parameter overrides for the default configuration.
            _callbacks (dict, optional): Dictionary of callback functions to be executed during training.
        """
        if overrides is None:
            overrides = {}
        overrides["task"] = "segment-intensity"
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg: dict | str | None = None, weights: str | Path | None = None, verbose: bool = True):
        """Initialize and return a SegmentationIntensityModel with specified configuration and weights.

        Args:
            cfg (dict | str, optional): Model configuration. Can be a dictionary, a path to a YAML file, or None.
            weights (str | Path, optional): Path to the pretrained weights file.
            verbose (bool): Whether to display model information during initialization.

        Returns:
            (SegmentationIntensityModel): Initialized segmentation-intensity model with weights loaded if specified.

        Examples:
            >>> trainer = SegmentationIntensityTrainer()
            >>> model = trainer.get_model(cfg="yolo26n-seg-intensity.yaml")
            >>> model = trainer.get_model(weights="yolo26n-seg-intensity.pt", verbose=False)
        """
        model = self.set_model_names_for_load(
            SegmentationIntensityModel(
                cfg, nc=self.data["nc"], ni=int(self.data["ni"]), ch=self.data["channels"], verbose=verbose and RANK == -1
            )
        )
        if weights:
            model.load(weights)
        return model

    def set_model_attributes(self):
        """Set model attributes and class-specific intensity levels based on dataset information."""
        super().set_model_attributes()
        model = unwrap_model(self.model)
        head = model.model[-1]
        if self.args.single_cls:
            raise ValueError("single_cls is incompatible with class-specific intensity levels.")
        intensity_mask = torch.as_tensor(
            self.data["intensity_mask"], dtype=torch.bool, device=head.int_mask.device
        )
        if intensity_mask.shape != head.int_mask.shape:
            raise ValueError(f"intensity_mask must have shape {tuple(head.int_mask.shape)}.")
        if not intensity_mask.any(dim=1).all():
            raise ValueError("Every defect class must allow at least one intensity level.")
        head.int_mask.copy_(intensity_mask)
        model.ni = head.ni

    def get_validator(self):
        """Return an instance of SegmentationIntensityValidator for model validation."""
        head = unwrap_model(self.model).model[-1]
        bbox_loss_name = "dfl_loss" if head.reg_max > 1 else "l1_loss"
        self.loss_names = "box_loss", "seg_loss", "cls_loss", bbox_loss_name, "sem_loss", "int_loss"
        return yolo.segmentintensity.SegmentationIntensityValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
