from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from core.generator import MARPGenerator
from core.clip_backbone import CLIPBackbone
from marp.losses import weighted_query_set_ranking_loss


def build_adv_batch(
    model: MARPGenerator,
    backbone: CLIPBackbone,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    epsilon: float,
) -> Dict[str, torch.Tensor]:
    """Build one adversarial batch for a view-conditioned perturbation.

    The perturbation is generated from the same view that it is applied to:
    delta_j = G(CLIP(x_j), T), x_adv_j = x_j + delta_j.
    """
    target_image = batch["target_image"].to(device, non_blocking=True)
    query_embeds = batch["query_embeds"].to(device, non_blocking=True)
    query_mask = batch["query_mask"].to(device, non_blocking=True)
    query_weights = batch["query_weights"].to(device, non_blocking=True)
    target_image_ids = batch["target_image_id"].to(device, non_blocking=True)
    target_image_indices = batch["target_image_index"].to(device, non_blocking=True)

    with torch.no_grad():
        image_feat = backbone.encode_image(target_image)

    raw_noise, pooled_queries = model(
        image_feat=image_feat,
        query_embeds=query_embeds,
        query_mask=query_mask,
        query_weights=query_weights,
    )
    noise = raw_noise.clamp(min=-epsilon, max=epsilon)
    adv_image = (target_image + noise).clamp(min=0.0, max=1.0)
    adv_image_feat = backbone.encode_image(adv_image)

    return {
        "target_image": target_image,
        "query_embeds": query_embeds,
        "query_mask": query_mask,
        "query_weights": query_weights,
        "target_image_ids": target_image_ids,
        "target_image_indices": target_image_indices,
        "image_feat": image_feat,
        "pooled_queries": pooled_queries,
        "raw_noise": raw_noise,
        "noise": noise,
        "adv_image": adv_image,
        "adv_image_feat": adv_image_feat,
    }


def build_transfer_adv_batch(
    model: MARPGenerator,
    backbone: CLIPBackbone,
    source_batch: Dict[str, torch.Tensor],
    apply_batch: Dict[str, torch.Tensor],
    device: torch.device,
    epsilon: float,
) -> Dict[str, torch.Tensor]:
    """Generate a perturbation from source view and apply it to another view.

    This implements original-transfer modes. Typically source_batch is the
    deterministic original/center-crop view x0, while apply_batch is x0, x1, or x2.
    The same delta_0 = G(CLIP(x0), T) is applied to all target views.
    """
    source_image = source_batch["target_image"].to(device, non_blocking=True)
    target_image = apply_batch["target_image"].to(device, non_blocking=True)
    query_embeds = source_batch["query_embeds"].to(device, non_blocking=True)
    query_mask = source_batch["query_mask"].to(device, non_blocking=True)
    query_weights = source_batch["query_weights"].to(device, non_blocking=True)
    target_image_ids = apply_batch["target_image_id"].to(device, non_blocking=True)
    target_image_indices = apply_batch["target_image_index"].to(device, non_blocking=True)

    with torch.no_grad():
        source_feat = backbone.encode_image(source_image)
        image_feat = backbone.encode_image(target_image)

    raw_noise, pooled_queries = model(
        image_feat=source_feat,
        query_embeds=query_embeds,
        query_mask=query_mask,
        query_weights=query_weights,
    )
    noise = raw_noise.clamp(min=-epsilon, max=epsilon)
    adv_image = (target_image + noise).clamp(min=0.0, max=1.0)
    adv_image_feat = backbone.encode_image(adv_image)

    return {
        "target_image": target_image,
        "query_embeds": query_embeds,
        "query_mask": query_mask,
        "query_weights": query_weights,
        "target_image_ids": target_image_ids,
        "target_image_indices": target_image_indices,
        "image_feat": image_feat,
        "source_feat": source_feat,
        "pooled_queries": pooled_queries,
        "raw_noise": raw_noise,
        "noise": noise,
        "adv_image": adv_image,
        "adv_image_feat": adv_image_feat,
    }


def _metrics_from_outputs(outputs: Dict[str, torch.Tensor], rank_loss: torch.Tensor, total_loss: torch.Tensor) -> Dict[str, float]:
    feat_shift = (outputs["image_feat"] - outputs["adv_image_feat"]).norm(dim=-1)
    return {
        "loss": float(total_loss.item()),
        "rank_loss": float(rank_loss.item()),
        "noise_l1_mean": float(outputs["noise"].abs().mean().item()),
        "noise_linf": float(outputs["noise"].abs().max().item()),
        "feature_shift_l2_mean": float(feat_shift.mean().item()),
    }


def _assert_aligned_batches(batches: Sequence[dict]) -> None:
    first_ids = batches[0]["task_id"]
    for batch in batches[1:]:
        if first_ids != batch["task_id"]:
            raise RuntimeError("Multi-view dataloaders are misaligned. Use shuffle=False for all aligned loaders.")


def _aggregate_outputs_loss(
    outputs: Sequence[Dict[str, torch.Tensor]],
    image_bank: torch.Tensor,
    negative_mode: str = "full",
    negative_bank_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean query-set ranking loss over the views of one task batch."""
    rank_losses = [
        weighted_query_set_ranking_loss(
            query_embeds=out["query_embeds"],
            query_mask=out["query_mask"],
            query_weights=out["query_weights"],
            adv_image_feat=out["adv_image_feat"],
            image_bank=image_bank,
            target_image_indices=out["target_image_indices"],
            negative_mode=negative_mode,
            negative_bank_size=negative_bank_size,
        )
        for out in outputs
    ]
    rank_loss = torch.stack(rank_losses).mean()
    return rank_loss, rank_loss


def _update_running_from_outputs(running: Dict[str, float], outputs: Sequence[Dict[str, torch.Tensor]], loss: torch.Tensor, rank_loss: torch.Tensor) -> None:
    noise_l1_means = [out["noise"].abs().mean() for out in outputs]
    noise_linfs = [out["noise"].abs().max() for out in outputs]
    feature_shifts = [(out["image_feat"] - out["adv_image_feat"]).norm(dim=-1).mean() for out in outputs]
    running["loss"] += float(loss.item())
    running["rank_loss"] += float(rank_loss.item())
    running["noise_l1_mean"] += float(torch.stack(noise_l1_means).mean().item())
    running["noise_linf"] += float(torch.stack(noise_linfs).max().item())
    running["feature_shift_l2_mean"] += float(torch.stack(feature_shifts).mean().item())
    running["steps"] += 1.0


def run_one_epoch_single_view(
    model: MARPGenerator,
    backbone: CLIPBackbone,
    dataloader,
    image_bank: torch.Tensor,
    device: torch.device,
    epsilon: float,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "Epoch",
    negative_mode: str = "full",
    negative_bank_size: int | None = None,
) -> Dict[str, float]:
    """Run one epoch with one sampled view a(x) per task."""
    is_train = optimizer is not None
    model.train(is_train)
    image_bank = F.normalize(image_bank.to(device), dim=-1)
    running: Dict[str, float] = {
        "loss": 0.0,
        "rank_loss": 0.0,
        "noise_l1_mean": 0.0,
        "noise_linf": 0.0,
        "feature_shift_l2_mean": 0.0,
        "steps": 0.0,
    }

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batch in tqdm(dataloader, desc=desc, leave=False):
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            outputs = build_adv_batch(model, backbone, batch, device, epsilon)
            loss = weighted_query_set_ranking_loss(
                query_embeds=outputs["query_embeds"],
                query_mask=outputs["query_mask"],
                query_weights=outputs["query_weights"],
                adv_image_feat=outputs["adv_image_feat"],
                image_bank=image_bank,
                target_image_indices=outputs["target_image_indices"],
                negative_mode=negative_mode,
                negative_bank_size=negative_bank_size,
            )
            if is_train:
                loss.backward()
                optimizer.step()

            record = _metrics_from_outputs(outputs, loss, loss)
            for k, v in record.items():
                running[k] += v
            running["steps"] += 1.0

    steps = max(int(running["steps"]), 1)
    metrics = {k: (v / steps if k != "steps" else v) for k, v in running.items()}
    metrics["negative_mode"] = negative_mode
    metrics["negative_bank_size"] = -1 if negative_bank_size is None else int(negative_bank_size)
    return metrics


def run_one_epoch_view_list(
    model: MARPGenerator,
    backbone: CLIPBackbone,
    dataloaders: Sequence,
    image_bank: torch.Tensor,
    device: torch.device,
    epsilon: float,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "Epoch",
    transfer_from_first: bool = False,
    negative_mode: str = "full",
    negative_bank_size: int | None = None,
) -> Dict[str, float]:
    """Run one epoch over an aligned list of views."""
    if len(dataloaders) < 1:
        raise ValueError("At least one dataloader is required")
    is_train = optimizer is not None
    model.train(is_train)
    image_bank = F.normalize(image_bank.to(device), dim=-1)
    running: Dict[str, float] = {
        "loss": 0.0,
        "rank_loss": 0.0,
        "noise_l1_mean": 0.0,
        "noise_linf": 0.0,
        "feature_shift_l2_mean": 0.0,
        "num_views": float(len(dataloaders)),
        "transfer_from_first": float(transfer_from_first),
        "steps": 0.0,
    }

    total = min(len(loader) for loader in dataloaders)
    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batches in tqdm(zip(*dataloaders), desc=desc, leave=False, total=total):
            batches = list(batches)
            _assert_aligned_batches(batches)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            if transfer_from_first:
                source_batch = batches[0]
                outputs = [build_transfer_adv_batch(model, backbone, source_batch, batch, device, epsilon) for batch in batches]
            else:
                outputs = [build_adv_batch(model, backbone, batch, device, epsilon) for batch in batches]

            loss, rank_loss = _aggregate_outputs_loss(
                outputs=outputs,
                image_bank=image_bank,
                negative_mode=negative_mode,
                negative_bank_size=negative_bank_size,
            )
            if is_train:
                loss.backward()
                optimizer.step()

            _update_running_from_outputs(running, outputs, loss, rank_loss)

    steps = max(int(running["steps"]), 1)
    metrics = {k: (v / steps if k not in {"steps", "num_views", "transfer_from_first"} else v) for k, v in running.items()}
    metrics["negative_mode"] = negative_mode
    metrics["negative_bank_size"] = -1 if negative_bank_size is None else int(negative_bank_size)
    return metrics
