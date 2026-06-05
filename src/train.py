import gc
import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.profiler import profile, ProfilerActivity, record_function, tensorboard_trace_handler
from metrics import AverageMeter
from dataset import download_coco_selective
from config import (
    DEVICE,
    EPOCHS,
    IMAGE_SIZE,
    NUM_QUERIES,
    SELECTED_CLASSES,
)

def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    writer=None,
    log_every=20,
):
    model.train()
    criterion.train()

    total_loss_meter = AverageMeter()
    ce_loss_meter = AverageMeter()
    bbox_loss_meter = AverageMeter()
    giou_loss_meter = AverageMeter()

    pbar = tqdm(data_loader, desc=f"Train epoch {epoch}")

    for step, (images, targets, image_ids) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        outputs = model(images)

        loss_dict = criterion(outputs, targets)
        criterion_weight_dict = criterion.weight_dict

        total_loss = sum(
            loss_dict[k] * criterion_weight_dict[k]
            for k in loss_dict.keys()
            if k in criterion_weight_dict
        )

        optimizer.zero_grad()
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=0.1,
        )

        optimizer.step()

        batch_size = len(images)

        total_loss_meter.update(total_loss.item(), batch_size)

        if "loss_ce" in loss_dict:
            ce_loss_meter.update(loss_dict["loss_ce"].item(), batch_size)

        if "loss_bbox" in loss_dict:
            bbox_loss_meter.update(loss_dict["loss_bbox"].item(), batch_size)

        if "loss_giou" in loss_dict:
            giou_loss_meter.update(loss_dict["loss_giou"].item(), batch_size)

        global_step = epoch * len(data_loader) + step

        if writer is not None:
            writer.add_scalar(
                "train/loss_total_step",
                total_loss.item(),
                global_step,
            )

            for loss_name, loss_value in loss_dict.items():
                if torch.is_tensor(loss_value):
                    writer.add_scalar(
                        f"train/{loss_name}_step",
                        loss_value.item(),
                        global_step,
                    )

            writer.add_scalar(
                "train/lr",
                optimizer.param_groups[0]["lr"],
                global_step,
            )

        pbar.set_postfix(
            total=total_loss_meter.avg,
            ce=ce_loss_meter.avg,
            bbox=bbox_loss_meter.avg,
            giou=giou_loss_meter.avg,
        )

    if writer is not None:
        writer.add_scalar("train/loss_total_epoch", total_loss_meter.avg, epoch)
        writer.add_scalar("train/loss_ce_epoch", ce_loss_meter.avg, epoch)
        writer.add_scalar("train/loss_bbox_epoch", bbox_loss_meter.avg, epoch)
        writer.add_scalar("train/loss_giou_epoch", giou_loss_meter.avg, epoch)

    return {
        "loss_total": total_loss_meter.avg,
        "loss_ce": ce_loss_meter.avg,
        "loss_bbox": bbox_loss_meter.avg,
        "loss_giou": giou_loss_meter.avg,
    }

@torch.no_grad()
def validate_one_epoch(
    model,
    criterion,
    data_loader,
    device,
    epoch,
    writer=None,
):
    model.eval()
    criterion.eval()

    total_loss_meter = AverageMeter()
    ce_loss_meter = AverageMeter()
    bbox_loss_meter = AverageMeter()
    giou_loss_meter = AverageMeter()

    pbar = tqdm(data_loader, desc=f"Val epoch {epoch}")

    for step, (images, targets, image_ids) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        outputs = model(images)

        loss_dict = criterion(outputs, targets)
        criterion_weight_dict = criterion.weight_dict

        total_loss = sum(
            loss_dict[k] * criterion_weight_dict[k]
            for k in loss_dict.keys()
            if k in criterion_weight_dict
        )

        batch_size = len(images)

        total_loss_meter.update(total_loss.item(), batch_size)

        if "loss_ce" in loss_dict:
            ce_loss_meter.update(loss_dict["loss_ce"].item(), batch_size)

        if "loss_bbox" in loss_dict:
            bbox_loss_meter.update(loss_dict["loss_bbox"].item(), batch_size)

        if "loss_giou" in loss_dict:
            giou_loss_meter.update(loss_dict["loss_giou"].item(), batch_size)

        pbar.set_postfix(
            total=total_loss_meter.avg,
            ce=ce_loss_meter.avg,
            bbox=bbox_loss_meter.avg,
            giou=giou_loss_meter.avg,
        )

    if writer is not None:
        writer.add_scalar("val/loss_total_epoch", total_loss_meter.avg, epoch)
        writer.add_scalar("val/loss_ce_epoch", ce_loss_meter.avg, epoch)
        writer.add_scalar("val/loss_bbox_epoch", bbox_loss_meter.avg, epoch)
        writer.add_scalar("val/loss_giou_epoch", giou_loss_meter.avg, epoch)

    return {
        "loss_total": total_loss_meter.avg,
        "loss_ce": ce_loss_meter.avg,
        "loss_bbox": bbox_loss_meter.avg,
        "loss_giou": giou_loss_meter.avg,
    }


def run_profiler(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    steps=50,
):
    model.train()
    criterion.train()

    activities = [ProfilerActivity.CPU]

    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    trace_dir = PROFILER_DIR / "detr_trace"

    with profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=5,
            warmup=5,
            active=steps,
            repeat=1,
        ),
        on_trace_ready=tensorboard_trace_handler(str(trace_dir)),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:

        step_count = 0

        while step_count < steps + 10:
            for images, targets, image_ids in data_loader:
                images = [img.to(device) for img in images]
                targets = [
                    {k: v.to(device) for k, v in t.items()}
                    for t in targets
                ]

                optimizer.zero_grad()

                with record_function("detr_forward"):
                    outputs = model(images)
                    loss_dict = criterion(outputs, targets)

                    total_loss = sum(
                        loss_dict[k] * criterion.weight_dict[k]
                        for k in loss_dict.keys()
                        if k in criterion.weight_dict
                    )

                with record_function("detr_backward"):
                    total_loss.backward()
                    optimizer.step()

                prof.step()
                step_count += 1

                if step_count >= steps + 10:
                    break

    print(f"Profiler trace saved to: {trace_dir}")

def train():
    writer = SummaryWriter(log_dir=str(LOG_DIR / "detr_coco_subset"))
    best_val_loss = float("inf")
    
    try:
        for epoch in range(EPOCHS):
            train_metrics = train_one_epoch(
                model=model,
                criterion=criterion,
                data_loader=train_loader,
                optimizer=optimizer,
                device=DEVICE,
                epoch=epoch,
                writer=writer,
            )
            
            val_metrics = validate_one_epoch(
                model=model,
                criterion=criterion,
                data_loader=val_loader,
                device=DEVICE,
                epoch=epoch,
                writer=writer,
            )
            
            scheduler.step()
            
            print()
            print(f"Epoch {epoch + 1}/{EPOCHS}")
            print("Train:", train_metrics)
            print("Val:  ", val_metrics)
            
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["loss_total"],
                "selected_classes": SELECTED_CLASSES,
                "num_classes": len(SELECTED_CLASSES),
                "num_queries": NUM_QUERIES,
            }
            
            torch.save(
                checkpoint,
                CHECKPOINT_DIR / f"detr_epoch_{epoch + 1}.pth",
            )
            
            if val_metrics["loss_total"] < best_val_loss:
                best_val_loss = val_metrics["loss_total"]
                torch.save(
                    checkpoint,
                    CHECKPOINT_DIR / "detr_best.pth",
                )
                print("Saved best checkpoint.")
    
    finally:
        writer.close()
        if hasattr(train_loader, '_iterator'):
            del train_loader._iterator
        if hasattr(val_loader, '_iterator'):
            del val_loader._iterator
        gc.collect()

train()