# Ultralytics ≡ƒÜÇ AGPL-3.0 License - https://ultralytics.com/license

import torch

from ultralytics.engine.results import Boxes, Results
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils import nms, ops


class DetectionIntensityPredictor(DetectionPredictor):
    """A class extending the DetectionPredictor class for prediction based on an intensity-aware detection model.

    This predictor specializes in object detection tasks, processing model outputs into detection results with
    bounding boxes, class predictions, and the intensity level associated with each detection.

    Attributes:
        args (namespace): Configuration arguments for the predictor.
        model (nn.Module): The intensity-aware detection model used for inference.
        batch (list): Batch of images and metadata for processing.

    Methods:
        postprocess: Process raw model predictions into detection results with intensity levels.
        _append_intensity: Add the predicted class-specific intensity level and confidence to detections.
        construct_result: Create a single Results object from a prediction.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.yolo.detectintensity import DetectionIntensityPredictor
        >>> args = dict(model="yolo26n-det-intensity.pt", source=ASSETS)
        >>> predictor = DetectionIntensityPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        """Post-process predictions and return a list of Results objects with intensity predictions.

        This method applies non-maximum suppression to raw model predictions, selects the intensity distribution
        corresponding to each predicted class, and prepares results for visualization and further analysis.

        Args:
            preds (torch.Tensor): Raw predictions from the model.
            img (torch.Tensor): Processed input image tensor in model input format.
            orig_imgs (torch.Tensor | list): Original input images before preprocessing.
            **kwargs (Any): Additional keyword arguments, including an optional IoU threshold.

        Returns:
            (list): List of Results objects containing post-processed detections and intensity predictions.

        Examples:
            >>> predictor = DetectionIntensityPredictor(overrides=dict(model="yolo26n-det-intensity.pt"))
            >>> results = predictor.predict("path/to/image.jpg")
            >>> processed_results = predictor.postprocess(preds, img, orig_imgs)
        """
        save_feats = getattr(self, "_feats", None) is not None
        end2end = getattr(self.model, "end2end", False)
        nc = len(self.model.names)
        raw_preds = preds[0] if isinstance(preds, tuple) else preds
        ni = (raw_preds.shape[1] - 4 - nc) // nc if not end2end else None
        outputs = nms.non_max_suppression(
            preds,
            self.args.conf,
            kwargs.pop("iou", self.args.iou),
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

        if not end2end:
            if ni <= 0 or raw_preds.shape[1] != 4 + nc + nc * ni:
                raise ValueError("Intensity prediction output must contain one ni-wide vector per class.")
            outputs = [
                self._append_intensity(detections, nc, ni)
                for detections in outputs
            ]

        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
        results = self.construct_results(outputs, img, orig_imgs)

        if save_feats:
            for result, features in zip(results, obj_feats):
                result.feats = features
        return results

    @staticmethod
    def _append_intensity(detections: torch.Tensor, nc: int, ni: int) -> torch.Tensor:
        """Select the predicted class-specific intensity level and confidence for each detection.

        Args:
            detections (torch.Tensor): Detections containing boxes, scores, classes, and intensity distributions.
            nc (int): Number of detection classes.
            ni (int): Number of intensity levels available for each class.

        Returns:
            (torch.Tensor): Detections with the predicted intensity level and its confidence appended.
        """
        if not len(detections):
            return detections.new_zeros((0, 8))
        intensity = detections[:, 6:].view(-1, nc, ni)
        cls = detections[:, 5].long()
        intensity = intensity[torch.arange(len(detections), device=detections.device), cls]
        confidence, level = intensity.max(dim=1, keepdim=True)
        return torch.cat((detections[:, :6], level.to(detections.dtype) + 1, confidence), dim=1)

    def construct_result(self, pred, img, orig_img, img_path):
        """Construct a single Results object from one image prediction.

        Args:
            pred (torch.Tensor): Predicted boxes, scores, classes, intensity levels, and intensity confidences.
            img (torch.Tensor): Preprocessed image tensor used for inference.
            orig_img (np.ndarray): Original image before preprocessing.
            img_path (str): Path to the original image file.

        Returns:
            (Results): Result object containing the original image, scaled boxes, and intensity predictions.
        """
        pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
        return Results(
            orig_img,
            path=img_path,
            names=self.model.names,
            boxes=Boxes(
                pred[:, :6], 
                orig_img.shape[:2], 
                int=pred[:, 6], 
                int_prob=pred[:, 7]),
        )