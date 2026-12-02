"""
src/training/module.py — Model-agnostic PyTorch Lightning module.

Works with any model registered in src/models/registry.py.
Teammates swap models by changing model.name in their config —
nothing here needs to change.
"""

import torch
import torch.nn.functional as F
import pytorch_lightning as pl

from src.models.registry import build_model
from src.training.losses import build_loss
from src.evaluation.metrics import compute_metrics, classification_metrics  # lives in evaluation/


def build_teacher(cfg: dict) -> torch.nn.Module:
    """Load a frozen 24L Prithvi teacher (either fine-tuned LoRA checkpoint or raw pretrained base encoder)."""
    from src.models.prithvi_fcn import PrithviFCNSegmentor

    params = cfg["model"]["params"]
    ckpt_path = cfg.get("teacher_ckpt") or params.get("teacher_ckpt") or params.get("init_from")
    weights_path = cfg.get("teacher_weights_path")
    if weights_path is None:
        weights_path = params.get("weights_path", "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt")

    if ckpt_path:
        lora_rank = int(cfg.get("teacher_lora_rank", params.get("lora_rank", 8)))
        lora_alpha = int(cfg.get("teacher_lora_alpha", params.get("lora_alpha", 8)))
        teacher = PrithviFCNSegmentor(
            weights_path=weights_path,
            num_classes=params["num_classes"],
            adaptation="lora",
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            randomized=not bool(weights_path),
        )
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        teacher.load_state_dict(sd, strict=True)
    else:
        if float(cfg.get("distill_weight", 1.0)) > 0:
            raise ValueError(
                "teacher_ckpt is required when distill_weight > 0; set distill_weight: 0.0 "
                "for feature-only distillation from the pretrained base encoder."
            )
        teacher = PrithviFCNSegmentor(
            weights_path=weights_path,
            num_classes=params["num_classes"],
            adaptation="linear_probe",
            randomized=not bool(weights_path),
        )

    for prm in teacher.parameters():
        prm.requires_grad = False
    return teacher.eval()


def teacher_forward(teacher: torch.nn.Module, x: torch.Tensor, need_logits: bool = True):
    """Run teacher forward pass and return (logits_or_None, spatial_features [B, 1024, 32, 32])."""
    feats = teacher.encoder.forward_features(x)
    spatial = teacher.encoder.prepare_features_for_image_model([feats[-1]])[0]
    logits = teacher.decoder(spatial) if need_logits else None
    return logits, spatial


class SegmentationModule(pl.LightningModule):
    """
    Shared Lightning module for all segmentation models.

    Handles:
      - Model instantiation via registry
      - Combined CE + Dice loss (+ optional logit KL and spatial feature MSE KD)
      - mean_iou / burn_iou / bg_iou logging
      - AdamW + CosineAnnealing LR schedule
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg

        # Model — driven entirely by config, not hardcoded
        self.model = build_model(cfg["model"])

        # Loss — shared across all models
        self.criterion = build_loss(cfg["loss"])

        # Optional knowledge distillation from a frozen Prithvi LoRA teacher.
        # Stored inside a 1-tuple so PyTorch doesn't register teacher params/buffers
        # as student parameters or duplicate them in student checkpoints/counts.
        self._teacher_holder = None
        self.distill = bool(cfg.get("distill", False))
        if self.distill:
            self.distill_T = float(cfg.get("distill_T", 2.0))
            self.distill_weight = float(cfg.get("distill_weight", 1.0))
            self.feat_distill = float(cfg.get("feat_distill", 0.0))
            self._teacher_holder = (build_teacher(cfg),)
        self.aux_loss_weight = float(cfg.get("aux_loss_weight", 0.0))

    @property
    def teacher(self):
        return self._teacher_holder[0] if self._teacher_holder is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def on_fit_start(self):
        if self.teacher is not None:
            self.teacher.to(self.device)
            self.teacher.eval()

    def on_train_epoch_start(self):
        if hasattr(self.model, "set_epoch"):
            self.model.set_epoch(int(self.current_epoch))
        elif hasattr(self.model, "current_epoch"):
            self.model.current_epoch = int(self.current_epoch)

    def on_validation_start(self):
        if hasattr(self.model, "set_epoch") and int(self.current_epoch) > 0:
            self.model.set_epoch(int(self.current_epoch))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()  # Keep teacher BatchNorm/dropout frozen during student training
        return self

    def _distill_loss(self, imgs: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        teacher = self.teacher
        if next(teacher.parameters()).device != imgs.device:
            teacher.to(imgs.device)
        teacher.eval()

        with torch.no_grad():
            t_logits, t_feats = teacher_forward(teacher, imgs, need_logits=(self.distill_weight > 0))

        loss = logits.new_zeros(())
        if self.distill_weight > 0 and t_logits is not None:
            T = self.distill_T
            kl = F.kl_div(
                F.log_softmax(logits.float() / T, dim=1),
                F.softmax(t_logits.float() / T, dim=1),
                reduction="none",
            ).sum(dim=1).mean() * (T * T)
            loss = loss + self.distill_weight * kl
            self.log("train/distill_kl", kl, on_step=False, on_epoch=True)

        s_feats = getattr(self.model, "last_spatial_features", None)
        if self.feat_distill > 0 and s_feats is not None:
            mse = F.mse_loss(s_feats.float(), t_feats.float())
            loss = loss + self.feat_distill * mse
            self.log("train/feat_mse", mse, on_step=False, on_epoch=True)
        return loss

    def _shared_step(self, batch: tuple, stage: str) -> torch.Tensor:
        imgs, masks = batch
        logits  = self(imgs)                                              # (B, C, H, W)
        loss    = self.criterion(logits, masks)
        if stage == "train" and self.aux_loss_weight > 0:
            aux_logits = getattr(self.model, "last_aux_logits", None)
            if aux_logits:
                aux_loss = logits.new_zeros(())
                for a_logit in aux_logits:
                    a_up = F.interpolate(
                        a_logit, size=masks.shape[-2:], mode="bilinear", align_corners=True
                    )
                    aux_loss = aux_loss + self.criterion(a_up, masks)
                aux_loss = aux_loss / len(aux_logits)
                loss = loss + self.aux_loss_weight * aux_loss
                self.log("train/aux_loss", aux_loss, on_step=False, on_epoch=True)
        if self.teacher is not None and stage == "train":
            loss = loss + self._distill_loss(imgs, logits)
        metrics = compute_metrics(logits, masks, self.cfg["model"]["params"]["num_classes"])

        on_step = (stage == "train")
        self.log(f"{stage}/loss",           loss,                      on_step=on_step, on_epoch=True, prog_bar=True)
        self.log(f"{stage}/mean_iou",       metrics["mean_iou"],       on_step=False,   on_epoch=True, prog_bar=True)
        self.log(f"{stage}/burn_iou",       metrics["burn_iou"],       on_step=False,   on_epoch=True, prog_bar=True)
        self.log(f"{stage}/bg_iou",         metrics["bg_iou"],         on_step=False,   on_epoch=True)
        self.log(f"{stage}/burn_precision", metrics["burn_precision"], on_step=False,   on_epoch=True)
        self.log(f"{stage}/burn_recall",    metrics["burn_recall"],    on_step=False,   on_epoch=True)
        self.log(f"{stage}/burn_dice",      metrics["burn_dice"],      on_step=False,   on_epoch=True)
        self.log(f"{stage}/pixel_accuracy", metrics["pixel_accuracy"], on_step=False,   on_epoch=True)
        return loss

    def training_step(self, batch, _):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, _):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        opt = self.cfg["optimizer"]
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr           = opt["lr"],
            weight_decay = opt["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max   = self.cfg["trainer"]["max_epochs"],
            eta_min = opt["lr"] * 0.01,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class ClassificationModule(pl.LightningModule):
    """
    Shared Lightning module for single-label image classification (EuroSAT).

    Mirrors SegmentationModule but for (imgs, labels) batches with (B, C) logits:
      - Model instantiation via registry
      - CrossEntropy loss (loss.type == "cross_entropy")
      - accuracy / macro_f1 / macro_precision / macro_recall logging
      - AdamW + CosineAnnealing LR schedule (identical to SegmentationModule)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg
        self.model     = build_model(cfg["model"])
        self.criterion = build_loss(cfg["loss"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch: tuple, stage: str) -> torch.Tensor:
        imgs, labels = batch
        logits  = self(imgs)                                              # (B, C)
        loss    = self.criterion(logits, labels)
        metrics = classification_metrics(logits, labels, self.cfg["model"]["params"]["num_classes"])

        on_step = (stage == "train")
        self.log(f"{stage}/loss",            loss,                       on_step=on_step, on_epoch=True, prog_bar=True)
        self.log(f"{stage}/accuracy",        metrics["accuracy"],        on_step=False,   on_epoch=True, prog_bar=True)
        self.log(f"{stage}/macro_f1",        metrics["macro_f1"],        on_step=False,   on_epoch=True, prog_bar=True)
        self.log(f"{stage}/macro_precision", metrics["macro_precision"], on_step=False,   on_epoch=True)
        self.log(f"{stage}/macro_recall",    metrics["macro_recall"],    on_step=False,   on_epoch=True)
        return loss

    def training_step(self, batch, _):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, _):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        opt = self.cfg["optimizer"]
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr           = opt["lr"],
            weight_decay = opt["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max   = self.cfg["trainer"]["max_epochs"],
            eta_min = opt["lr"] * 0.01,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def build_module(cfg: dict) -> pl.LightningModule:
    """
    Task factory: pick the Lightning module from cfg['task'].
    Defaults to 'segmentation' so existing burn-scar configs are unchanged.
    """
    task = cfg.get("task", "segmentation")
    if task == "classification":
        return ClassificationModule(cfg)
    if task == "segmentation":
        return SegmentationModule(cfg)
    raise ValueError(f"Unknown task '{task}' (expected 'segmentation' or 'classification')")