def visualize_dataset_sample(dataset, index=None):
    if index is None:
        index = random.randint(0, len(dataset) - 1)

    image, target, image_id = dataset[index]

    img = image.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)

    h, w = image.shape[1], image.shape[2]

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(img)

    boxes = target["boxes"].numpy()
    labels = target["labels"].numpy()

    for box, label in zip(boxes, labels):
        cx, cy, bw, bh = box

        cx *= w
        cy *= h
        bw *= w
        bh *= h

        x = cx - bw / 2
        y = cy - bh / 2

        class_name = SELECTED_CLASSES[label]

        rect = patches.Rectangle(
            (x, y),
            bw,
            bh,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )

        ax.add_patch(rect)
        ax.text(
            x,
            y,
            class_name,
            color="white",
            fontsize=10,
            bbox=dict(facecolor="red", alpha=0.6),
        )

    ax.set_title(f"Image id: {image_id}")
    ax.axis("off")
    plt.show()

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