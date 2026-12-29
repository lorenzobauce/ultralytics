# Ultralytics ≡ƒÜÇ AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import torch

from ultralytics.engine.results import Boxes, Results
from ultralytics.models.yolo.segment import SegmentationPredictor
from ultralytics.utils import DEFAULT_CFG, nms, ops


class SegmentationIntensityPredictor(SegmentationPredictor):
    """A class extending the SegmentationPredictor class for instance segmentation with intensity classification.

    This predictor specializes in processing segmentation model outputs, handling bounding boxes, masks, and the
    intensity level associated with each predicted instance.

    Attributes:
        args (namespace): Configuration arguments for the predictor.
        model (nn.Module): The segmentation-intensity model used for inference.
        batch (list): Batch of images and metadata for processing.

    Methods:
        postprocess: Apply non-max suppression and process segmentation and intensity predictions.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.yolo.segmentintensity import SegmentationIntensityPredictor
        >>> args = dict(model="yolo26n-seg-intensity.pt", source=ASSETS)
        >>> predictor = SegmentationIntensityPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize the SegmentationIntensityPredictor with configuration, overrides, and callbacks.

        Args:
            cfg (dict): Configuration for the predictor.
            overrides (dict, optional): Configuration overrides that take precedence over cfg.
            _callbacks (dict, optional): Dictionary of callback functions to be invoked during prediction.
        """
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "segment-intensity"

    def postprocess(self, preds, img, orig_imgs):
        """Apply non-max suppression and process segmentation and intensity predictions for each image.

        Args:
            preds (tuple): Model predictions containing bounding boxes, scores, classes, mask coefficients, and mask
                prototypes.
            img (torch.Tensor): Input image tensor in model format, with shape (B, C, H, W).
            orig_imgs (list | torch.Tensor | np.ndarray): Original image or batch of images.

        Returns:
            (list): List of Results objects containing bounding boxes, masks, and per-instance intensity predictions.

        Examples:
            >>> predictor = SegmentationIntensityPredictor(overrides=dict(model="yolo26n-seg-intensity.pt"))
            >>> results = predictor.predict("path/to/image.jpg")
            >>> processed_results = predictor.postprocess(preds, img, orig_imgs)
        """

        # Extract protos - tuple if PyTorch model or array if exported
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        raw_preds = preds[0][0] if isinstance(preds[0], tuple) else preds[0]
        model = self.model.model
        nc, ni = model.nc, model.ni
        nm = proto.shape[1]
        end2end = getattr(self.model, "end2end", False)
        save_feats = getattr(self, "_feats", None) is not None
        outputs = nms.non_max_suppression(
            raw_preds,
            self.args.conf,
            self.args.iou,
            self.args.classes,
            self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=nc,
            end2end=end2end,
            return_idxs=save_feats,
        )
        if save_feats:
            outputs, keep_idxs = outputs
            obj_feats = self.get_obj_feats(self._feats, keep_idxs)
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        results = []
        for _, (pred, orig_img, img_path, proto_i) in enumerate(zip(outputs, orig_imgs, self.batch[0], proto)):
            if end2end:
                intensity = pred[:, 6:7]
                int_prob = pred[:, 7:8]
                mask_coeff = pred[:, 8 : 8 + nm]
            else:
                extra = pred[:, 6:]
                if extra.shape[1] != nc * ni + nm:
                    raise ValueError("Segmentation intensity output has an unexpected number of channels.")
                distributions = extra[:, : nc * ni].view(-1, nc, ni)
                classes = pred[:, 5].long()
                distributions = distributions[torch.arange(len(pred), device=pred.device), classes]
                int_prob, level = distributions.max(dim=1, keepdim=True)
                intensity = level.to(pred.dtype) + 1
                mask_coeff = extra[:, nc * ni :]

            if not len(pred):
                masks = None
            elif self.args.retina_masks:
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
                masks = ops.process_mask_native(proto_i, mask_coeff, pred[:, :4], orig_img.shape[:2])
            else:
                masks = ops.process_mask(proto_i, mask_coeff, pred[:, :4], img.shape[2:], upsample=True)
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            results.append(
                Results(
                    orig_img,
                    path=img_path,
                    names=self.model.names,
                    boxes=Boxes(
                        pred[:, :6],
                        orig_img.shape[:2],
                        int=intensity.view(-1),
                        int_prob=int_prob.view(-1),
                    ),
                    masks=masks,
                )
            )
        if save_feats:
            for result, features in zip(results, obj_feats):
                result.feats = features
        return results
