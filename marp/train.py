from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from taskbank.config import get_image_root, load_retrieval_yaml
from taskbank.io_utils import set_global_seed
from core.clip_backbone import CLIPBackbone
from core.generator import MARPGenerator
from core.utils import save_json
from marp.dataset import MARPTaskDataset, build_marp_dataloader
from marp.engine import run_one_epoch_single_view, run_one_epoch_view_list
from marp.transforms import build_eval_image_transform, build_train_image_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MARP: data augmentation for query-set-conditioned adversarial generation.")
    parser.add_argument("--config", type=str, default="configs/Retrieval_flickr.yaml")
    parser.add_argument("--train-root", type=str, required=True)
    parser.add_argument("--train-task-family", type=str, required=True)
    parser.add_argument("--train-coverage-param", type=str, required=True)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument("--val-task-family", type=str, default=None)
    parser.add_argument("--val-coverage-param", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--clip-model", type=str, default="ViT-B/32")
    parser.add_argument("--train-image-bank", type=str, required=True)
    parser.add_argument("--val-image-bank", type=str, default=None)
    parser.add_argument("--query-embed-source", type=str, choices=["task_cache", "feature_cache"], default="feature_cache")
    parser.add_argument("--feature-cache-dir", type=str, default=None)
    parser.add_argument("--train-feature-cache-dir", type=str, default=None)
    parser.add_argument("--val-feature-cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=16.0 / 255.0)
    parser.add_argument("--negative-mode", type=str, choices=["full", "hard", "random", "violating"], default="full")
    parser.add_argument("--negative-bank-size", type=int, default=None, help="Number of negatives for hard/random modes. Ignored for full/violating modes.")
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=True)

    parser.add_argument("--train-aug", type=str, default="medium", choices=["none", "weak", "medium", "anyattack"])
    parser.add_argument(
        "--aug-mode",
        type=str,
        default="single",
        choices=[
            "single",
            "multiview",
            "original+single",
            "original+multiview",
            "original-transfer-single",
            "original-transfer-multiview",
        ],
    )
    parser.add_argument(
        "--num-aug-views",
        type=int,
        default=None,
        help=(
            "Number of independently sampled augmented views. If omitted, legacy defaults are used: "
            "single=1, multiview=2, original+single/original-transfer-single=1, "
            "original+multiview/original-transfer-multiview=2."
        ),
    )
    return parser.parse_args()


def resolve_num_aug_views(aug_mode: str, num_aug_views: int | None) -> int:
    if num_aug_views is not None:
        if int(num_aug_views) < 1:
            raise ValueError("--num-aug-views must be >= 1 when provided")
        if aug_mode == "single" and int(num_aug_views) != 1:
            raise ValueError("--aug-mode single uses exactly one augmented view; use --aug-mode multiview for multiple augmented views")
        return int(num_aug_views)

    if aug_mode in {"single", "original+single", "original-transfer-single"}:
        return 1
    if aug_mode in {"multiview", "original+multiview", "original-transfer-multiview"}:
        return 2
    raise ValueError(f"Unsupported aug_mode={aug_mode}")


def save_checkpoint(path: str, epoch: int, model, optimizer, extra=None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "extra": extra or {},
    }, path)


def load_checkpoint(path: str, model, optimizer=None) -> dict:
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def find_latest_checkpoint(output_dir: str) -> str | None:
    candidates = sorted(glob.glob(os.path.join(output_dir, "checkpoint_epoch_*.pt")))
    best_path = os.path.join(output_dir, "best.pt")
    if os.path.isfile(best_path):
        candidates.append(best_path)
    if not candidates:
        return None
    scored = []
    for path in candidates:
        try:
            payload = torch.load(path, map_location="cpu")
            epoch = int(payload.get("epoch", -1))
            scored.append((epoch, path))
        except Exception:
            continue
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[-1][1]


def build_loader(
    root: str,
    task_family: str,
    coverage_param: str,
    image_root: str,
    image_transform,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    query_embed_source: str,
    feature_cache_dir: str | None,
    limit: int | None = None,
):
    dataset = MARPTaskDataset(
        root=root,
        task_family=task_family,
        coverage_param=coverage_param,
        image_root=image_root,
        image_transform=image_transform,
        query_embed_source=query_embed_source,
        feature_cache_dir=feature_cache_dir,
        image_id_to_index=None,
        limit=limit,
        return_meta=True,
    )
    return build_marp_dataloader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)


def main() -> None:
    args = parse_args()
    if args.negative_mode in {"hard", "random"} and (args.negative_bank_size is None or args.negative_bank_size <= 0):
        raise ValueError("--negative-bank-size must be positive when --negative-mode is hard or random.")
    if args.negative_mode in {"full", "violating"}:
        args.negative_bank_size = None

    set_global_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    save_json(os.path.join(args.output_dir, "train_args.json"), vars(args))

    cfg = load_retrieval_yaml(args.config)
    image_root = args.image_root or get_image_root(cfg)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    backbone = CLIPBackbone(openai_model_name=args.clip_model, device=device)
    train_transform = build_train_image_transform(args.train_aug)
    eval_transform = build_eval_image_transform()
    train_feature_cache_dir = args.train_feature_cache_dir or args.feature_cache_dir
    val_feature_cache_dir = args.val_feature_cache_dir or args.feature_cache_dir
    num_aug_views = resolve_num_aug_views(args.aug_mode, args.num_aug_views)

    aligned_mode = args.aug_mode != "single"
    train_shuffle = not aligned_mode

    train_loader = build_loader(
        args.train_root,
        args.train_task_family,
        args.train_coverage_param,
        image_root,
        train_transform,
        args.batch_size,
        args.num_workers,
        args.pin_memory,
        train_shuffle,
        args.query_embed_source,
        train_feature_cache_dir,
        args.limit_train,
    )

    train_original_loader = None
    train_view_loaders = []

    if args.aug_mode == "multiview":
        train_view_loaders = [train_loader] + [
            build_loader(
                args.train_root,
                args.train_task_family,
                args.train_coverage_param,
                image_root,
                train_transform,
                args.batch_size,
                args.num_workers,
                args.pin_memory,
                False,
                args.query_embed_source,
                train_feature_cache_dir,
                args.limit_train,
            )
            for _ in range(num_aug_views - 1)
        ]
    elif args.aug_mode in {"original+single", "original+multiview", "original-transfer-single", "original-transfer-multiview"}:
        train_original_loader = build_loader(
            args.train_root,
            args.train_task_family,
            args.train_coverage_param,
            image_root,
            eval_transform,
            args.batch_size,
            args.num_workers,
            args.pin_memory,
            False,
            args.query_embed_source,
            train_feature_cache_dir,
            args.limit_train,
        )
        train_view_loaders = [
            build_loader(
                args.train_root,
                args.train_task_family,
                args.train_coverage_param,
                image_root,
                train_transform,
                args.batch_size,
                args.num_workers,
                args.pin_memory,
                False,
                args.query_embed_source,
                train_feature_cache_dir,
                args.limit_train,
            )
            for _ in range(num_aug_views)
        ]

    val_loader = None
    if args.val_root and args.val_task_family and args.val_coverage_param:
        val_loader = build_loader(
            args.val_root,
            args.val_task_family,
            args.val_coverage_param,
            image_root,
            eval_transform,
            args.batch_size,
            args.num_workers,
            args.pin_memory,
            False,
            args.query_embed_source,
            val_feature_cache_dir,
            args.limit_val,
        )

    train_image_bank = torch.load(args.train_image_bank, map_location="cpu").float()
    val_image_bank = torch.load(args.val_image_bank, map_location="cpu").float() if args.val_image_bank else None

    model = MARPGenerator(embed_dim=args.embed_dim, condition_dim=args.embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    resume_path = args.resume or (find_latest_checkpoint(args.output_dir) if args.auto_resume else None)
    start_epoch = 1
    best_val = None
    if resume_path:
        payload = load_checkpoint(resume_path, model=model, optimizer=optimizer)
        start_epoch = int(payload.get("epoch", 0)) + 1
        maybe_val = payload.get("extra", {}).get("val")
        if isinstance(maybe_val, dict) and "loss" in maybe_val:
            best_val = float(maybe_val["loss"])
        print({"resume_from": resume_path, "resume_epoch": start_epoch})

    log_path = os.path.join(args.output_dir, "train_metrics.jsonl")
    mode = "a" if start_epoch > 1 else "w"
    with open(log_path, mode, encoding="utf-8") as _:
        pass

    for epoch in range(start_epoch, args.epochs + 1):
        if args.aug_mode == "single":
            train_metrics = run_one_epoch_single_view(
                model=model,
                backbone=backbone,
                dataloader=train_loader,
                image_bank=train_image_bank,
                device=device,
                epsilon=args.epsilon,
                optimizer=optimizer,
                desc="Train-Aug-Single",
                negative_mode=args.negative_mode,
                negative_bank_size=args.negative_bank_size,
            )
        elif args.aug_mode == "multiview":
            assert train_view_loaders
            train_metrics = run_one_epoch_view_list(
                model=model,
                backbone=backbone,
                dataloaders=train_view_loaders,
                image_bank=train_image_bank,
                device=device,
                epsilon=args.epsilon,
                optimizer=optimizer,
                desc=f"Train-Aug-MultiView-M{num_aug_views}",
                transfer_from_first=False,
                negative_mode=args.negative_mode,
                negative_bank_size=args.negative_bank_size,
            )
        else:
            assert train_original_loader is not None and train_view_loaders
            transfer_from_first = args.aug_mode in {"original-transfer-single", "original-transfer-multiview"}
            train_metrics = run_one_epoch_view_list(
                model=model,
                backbone=backbone,
                dataloaders=[train_original_loader] + train_view_loaders,
                image_bank=train_image_bank,
                device=device,
                epsilon=args.epsilon,
                optimizer=optimizer,
                desc=f"Train-Aug-{args.aug_mode}-M{num_aug_views}",
                transfer_from_first=transfer_from_first,
                negative_mode=args.negative_mode,
                negative_bank_size=args.negative_bank_size,
            )

        train_record = {"epoch": epoch, "train": train_metrics}
        print(train_record)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(train_record, ensure_ascii=False) + "\n")

        val_metrics = None
        if val_loader is not None and val_image_bank is not None:
            val_metrics = run_one_epoch_single_view(
                model=model,
                backbone=backbone,
                dataloader=val_loader,
                image_bank=val_image_bank,
                device=device,
                epsilon=args.epsilon,
                optimizer=None,
                desc="Val-Deterministic",
                negative_mode=args.negative_mode,
                negative_bank_size=args.negative_bank_size,
            )
            val_record = {"epoch": epoch, "val": val_metrics}
            print(val_record)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(val_record, ensure_ascii=False) + "\n")
            metric = val_metrics["loss"]
            if best_val is None or metric < best_val:
                best_val = metric
                save_checkpoint(os.path.join(args.output_dir, "best.pt"), epoch, model, optimizer, extra={"train": train_metrics, "val": val_metrics})

        if epoch % args.save_every == 0:
            save_checkpoint(os.path.join(args.output_dir, f"checkpoint_epoch_{epoch:03d}.pt"), epoch, model, optimizer, extra={"train": train_metrics, "val": val_metrics})


if __name__ == "__main__":
    main()
