import argparse
from copy import deepcopy
import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .augmentations import classroom, plain
from .pdf_index import add_paths, load_slides
from .visual_model import (DINO_MODES, RESNET_MODES, FrozenDINOv2, FrozenResNet, ResidualProjectionHead,
                           contrastive_loss, image_tensor, select_device)


def batch_indices(indices, size):
    return [indices[i:i + size] for i in range(0, len(indices), size)]


def transformed(slide, out_dir, size, augmentation, seed):
    with Image.open(out_dir / slide["image_path"]) as source:
        image = source.convert("RGB")
    if augmentation is not None:
        image.thumbnail((max(size), max(size)), Image.Resampling.BILINEAR)
        image = augmentation(image, np.random.default_rng(seed))
    return image_tensor(image, size)


def extract(encoder, slides, out_dir, indices, size, device, augmentation=None, seed=(0,)):
    features = []
    for batch in batch_indices(indices, size):
        tensors = [transformed(slides[i], out_dir, encoder.image_size, augmentation, [*seed, int(i)])
                   for i in batch]
        features.append(encoder(torch.stack(tensors).to(device)).cpu())
    return torch.cat(features)


@torch.no_grad()
def embed_features(features, head, device, size=256):
    if head is None:
        return F.normalize(features, dim=1).numpy()
    head.eval()
    return torch.cat([head(batch.to(device)).cpu() for batch in features.split(size)]).numpy()


def val_metrics(gallery, query, expected):
    order = np.argsort(-(query @ gallery.T), axis=1, kind="stable")[:, :3]
    hits = order == np.asarray(expected)[:, None]
    return {"top1": int(hits[:, 0].sum()), "top3": int(hits.any(axis=1).sum()), "total": len(expected)}


def plot_validation(log, path, modes):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    for axes, key, title in zip(figure.subplots(1, 2), ("top1", "top3"), ("Top-1", "Top-3")):
        baseline = log[modes[0]]["val"]
        axes.axhline(baseline[key] / baseline["total"], color="#64748b", linestyle="--",
                     label=modes[0])
        for mode, color in zip(modes[1:], ("#2563eb", "#0f766e")):
            history = log[mode]["history"]
            axes.plot([point["epoch"] for point in history],
                      [point[key] / point["total"] for point in history],
                      marker="o", color=color, label=mode)
        axes.set(title=title, xlabel="Epoch", ylim=(0, 1.03), xticks=range(1, log["epochs"] + 1))
        axes.yaxis.set_major_formatter(PercentFormatter(1))
        axes.grid(axis="y", alpha=0.25)
        axes.legend(loc="lower right")
    figure.suptitle(f"Synthetic validation · {log['val_pages']} queries · {log['gallery_pages']} candidates")
    figure.savefig(path, dpi=180)


def train(out_dir, *, epochs, batch_size, seed, val_count, backbone="resnet18", global_pool=False):
    started = perf_counter()
    torch.manual_seed(seed)
    device = select_device()
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    slides = load_slides(out_dir)
    train_ids = np.array([i for i, slide in enumerate(slides) if slide["split"] == "train"])
    val_ids = np.array([i for i, slide in enumerate(slides) if slide["split"] == "val"])
    if len(train_ids) < 2 or not len(val_ids):
        raise ValueError("需要至少两张训练页和一张验证页")
    val_seed = seed + 1_000_000
    val_ids = np.random.default_rng(val_seed).choice(val_ids, min(val_count, len(val_ids)), replace=False)
    rng = np.random.default_rng(seed)
    schedule = [batch_indices(rng.permutation(train_ids), batch_size) for _ in range(epochs)]
    # 保留末尾训练页，避免只有一对样本的 batch。
    for batches in schedule:
        if len(batches[-1]) == 1:
            tail = batches.pop()
            batches[-1] = np.concatenate([batches[-1], tail])
    order_digest = hashlib.sha256(np.concatenate([batch for epoch in schedule for batch in epoch]).tobytes()).hexdigest()
    destination = out_dir / "visual_v2" / ("resnet18_global" if global_pool else backbone)
    destination.mkdir(parents=True, exist_ok=True)
    if backbone == "resnet18":
        encoder = FrozenResNet(global_pool=global_pool)
        modes, augmentations = RESNET_MODES, (plain, classroom)
    else:
        encoder = FrozenDINOv2()
        modes, augmentations = DINO_MODES, (classroom,)
    encoder.to(device).eval()
    torch.save(encoder.state_dict(), destination / "backbone.pt")
    print(f"device={device}, train={len(train_ids)}, val={len(val_ids)}, gallery={len(slides)}", flush=True)

    inference_batch_size = min(batch_size, 24) if backbone == "dinov2" else batch_size
    direct_started = perf_counter()
    clean = extract(encoder, slides, out_dir, range(len(slides)), inference_batch_size, device)
    val = extract(encoder, slides, out_dir, val_ids, inference_batch_size, device, classroom, (val_seed,))
    direct = embed_features(clean, None, device)
    np.save(destination / f"{modes[0]}.npy", direct)
    baseline = val_metrics(direct, embed_features(val, None, device), val_ids)
    views = min(epochs, 8 if backbone == "resnet18" else 4)
    learning_rate = 1e-4 if backbone == "resnet18" else 3e-4
    steps = sum(map(len, schedule))
    log = dict(device=device.type, seed=seed, val_seed=val_seed, train_pages=len(train_ids),
               gallery_pages=len(slides), batch_size=batch_size, val_pages=len(val_ids),
               epochs=epochs, image_size=encoder.image_size, augmentation_views=views, learning_rate=learning_rate,
               train_order_sha256=order_digest, val_slide_ids=[slides[i]["slide_id"] for i in val_ids])
    log[modes[0]] = dict(seconds=round(perf_counter() - direct_started, 2), val=baseline, steps=0)
    print(f"{modes[0]} {log[modes[0]]}", flush=True)

    initial = deepcopy(ResidualProjectionHead(encoder.feature_dim).state_dict())
    for mode, augmentation in zip(modes[1:], augmentations):
        mode_started = perf_counter()
        head = ResidualProjectionHead(encoder.feature_dim).to(device)
        head.load_state_dict(initial)
        optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=3e-6)
        history = []
        augmented_views = []
        for epoch, batches in enumerate(schedule, 1):
            if epoch <= views:
                augmented_views.append(extract(encoder, slides, out_dir, train_ids, inference_batch_size,
                                               device, augmentation, (seed, epoch)))
            augmented = augmented_views[(epoch - 1) % views]
            head.train()
            loss_sum = torch.zeros((), device=device)
            for batch in batches:
                original = clean[batch].to(device)
                view = augmented[np.searchsorted(train_ids, batch)].to(device)
                loss = contrastive_loss(head(original), head(view), [slides[i]["slide_id"] for i in batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                loss_sum += loss.detach()
            gallery = embed_features(clean, head, device)
            metrics = dict(epoch=epoch, loss=round((loss_sum / len(batches)).item(), 5),
                           **val_metrics(gallery, embed_features(val, head, device), val_ids))
            history.append(metrics)
            print(f"{mode} {metrics}", flush=True)
        torch.save(head.state_dict(), destination / f"{mode}.pt")
        np.save(destination / f"{mode}.npy", gallery)
        log[mode] = dict(seconds=round(perf_counter() - mode_started, 2),
                         steps=steps, history=history)

    log["seconds"] = round(perf_counter() - started, 2)
    log["gallery_slide_ids"] = [slide["slide_id"] for slide in slides]
    (destination / "training.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    plot_validation(log, destination / "val_curves.png", modes)
    print(f"训练与缓存完成，用时 {log['seconds']} 秒，目录 {destination}", flush=True)
    return log


def main():
    parser = argparse.ArgumentParser(description="训练并缓存视觉检索特征")
    add_paths(parser)
    parser.add_argument("--backbone", choices=("resnet18", "dinov2"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-count", type=int, default=96)
    parser.add_argument("--global-pool", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.val_count < 1:
        parser.error("epochs、val-count 至少为 1，batch-size 至少为 2")
    if args.global_pool and args.backbone != "resnet18":
        parser.error("--global-pool 只支持 ResNet-18")
    train(args.out_dir, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
          val_count=args.val_count, backbone=args.backbone, global_pool=args.global_pool)


if __name__ == "__main__":
    main()
