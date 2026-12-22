import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.grid_batch_sampler import GridBatchSampler
from retrieval_metrics import RunningRetrieval
from tqdm import tqdm
from datasets.folder_datasets import (
    FolderTileDataset,
    extract_archives,
)
import argparse
from models.tile_transformer import TileTransformerEncoder
from losses.weighted_contrastive_loss import (
    metadata_similarity_from_gps,
    weighted_contrastive_loss,
)
import time
# ============================================================
# CONFIG
# ============================================================

# TAR_DIR = "Kaunas-30"

# Start SMALL for deliberate overfitting.
# TRAIN_JSON = "manifests/train_300000.json"
# VAL_JSON = "manifests/val_for_train_300000.json"

TRAIN_TARS = [
    "/home/vision4uav/reloc-lt-cities/Kaunas-30-4class/train/batch-2.tar",
]

VAL_TARS = [
    "/home/vision4uav/reloc-lt-cities/Kaunas-30-4class/validation/batch-11.tar",
]

EXTRACTED_DIR = "/home/vision4uav/reloc-lt-cities/Kaunas-30-4class/extracted"

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
EARLY_STOPPING_PATIENCE = 50
MIN_DELTA = 1e-6
IMAGE_SIZE = (1024, 1024)

BATCH_SIZE = 144
NUM_WORKERS = 8

EPOCHS = 500

LR = 3e-4

# Disable regularization while testing memorization.
WEIGHT_DECAY = 0.0

MARGIN = 1.0
EMBED_DIM = 512
NUM_LAYERS = 4
NUM_HEADS = 8
OUT_DIM = 512

SEED = 42

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--skip-extract",
    action="store_true",
    help="Skip extraction and use already extracted datasets"
)
parser.add_argument(
    "--cache-in-ram",
    action="store_true",
    help="Load compressed images into CPU RAM before training"
)
parser.add_argument("--sampling", choices=("grid", "grid-azimuth"), default="grid")
parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
parser.add_argument("--train-dir", help="Extracted training root containing cell directories")
parser.add_argument("--val-dir", help="Extracted validation root containing cell directories")
args = parser.parse_args()
if args.batch_size < 3 or args.batch_size % 3:
    parser.error("--batch-size must be a positive multiple of 3")
if bool(args.train_dir) != bool(args.val_dir):
    parser.error("--train-dir and --val-dir must be provided together")

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# RETRIEVAL METRIC
# ============================================================

@torch.no_grad()
def batch_retrieval_accuracy(z1, z2):
    """
    For every embedding in z1, find the most similar
    embedding in z2.

    Correct match should have the same batch index.

    Returns top-1 retrieval accuracy.
    """

    z1 = torch.nn.functional.normalize(
        z1.float(),
        dim=1,
    )

    z2 = torch.nn.functional.normalize(
        z2.float(),
        dim=1,
    )

    similarity = z1 @ z2.T

    predictions = similarity.argmax(dim=1)

    targets = torch.arange(
        z1.size(0),
        device=z1.device,
    )

    accuracy = (
        predictions == targets
    ).float().mean()

    return accuracy.item()


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss,
):

    checkpoint = {

        "epoch": epoch,

        "model_state": model.state_dict(),

        "optimizer_state": optimizer.state_dict(),

        "train_loss": train_loss,
        "val_loss": val_loss,

        "cfg": {
            "embed_dim": EMBED_DIM,
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "out_dim": OUT_DIM,
            "image_size": IMAGE_SIZE,
            "margin": MARGIN,
            "sampling": args.sampling,
            "metadata_weight": "bidirectional_mean",
            "batch_size": args.batch_size,
        },
    }

    torch.save(
        checkpoint,
        path,
    )


def batch_metadata_loss(
    embeddings,
    lat,
    lon,
    azimut,
    margin=1.0,
):
    """
    Compute weighted contrastive loss over every unique pair
    of different images in the batch.
    """

    batch_size = embeddings.shape[0]

    if batch_size < 2:
        return embeddings.sum() * 0.0

    # Generate all unique image pairs:
    # (0,1), (0,2), ..., (1,2), ...
    pair_indices = torch.triu_indices(
        batch_size,
        batch_size,
        offset=1,
        device=embeddings.device,
    )

    i = pair_indices[0]
    j = pair_indices[1]

    # Embedding pairs
    z1 = embeddings[i]
    z2 = embeddings[j]

    # Metadata-derived target similarity.
    # Embedding distance is symmetric, so the metadata target must be too.
    weight_ij = metadata_similarity_from_gps(lat[i], lon[i], azimut[i], lat[j], lon[j], azimut[j])
    weight_ji = metadata_similarity_from_gps(lat[j], lon[j], azimut[j], lat[i], lon[i], azimut[i])
    weight = 0.5 * (weight_ij + weight_ji)

    loss = weighted_contrastive_loss(
        z1=z1,
        z2=z2,
        weight=weight,
        margin=margin,
    )

    return loss

@torch.no_grad()
def validate(model, loader, margin):
    model.eval()
    retrieval = RunningRetrieval()

    running_loss = 0.0
    total_pairs = 0

    progress = tqdm(
        loader,
        desc="Validation",
        leave=True,
    )

    for batch in progress:
        v1 = batch[0].to(
            DEVICE,
            non_blocking=True,
        )

        lat = batch[2].to(
            device=DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        lon = batch[3].to(
            device=DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        azimut = batch[6].to(
            device=DEVICE,
            dtype=torch.float32,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(DEVICE == "cuda"),
        ):
            embeddings = model(v1)

            loss = batch_metadata_loss(
                embeddings=embeddings,
                lat=lat,
                lon=lon,
                azimut=azimut,
                margin=margin,
            )

        n = embeddings.size(0)
        num_pairs = n * (n - 1) // 2

        if num_pairs == 0:
            continue

        running_loss += loss.item() * num_pairs
        total_pairs += num_pairs

        retrieval.update(embeddings, batch[2], batch[3], batch[6])
        avg_loss = running_loss / total_pairs

        progress.set_postfix(
            val_loss=f"{avg_loss:.6f}",
            **retrieval.postfix(),
        )

    if total_pairs == 0:
        raise RuntimeError(
            "Validation produced no image pairs."
        )

    return running_loss / total_pairs

# ============================================================
# TRAIN
# ============================================================

def train():

    # --------------------------------------------------------
    # Setup
    # --------------------------------------------------------

    set_seed(SEED)
    checkpoint_dir = os.path.join(OUT_DIR, args.sampling)

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)

    print(f"Device:       {DEVICE}")
    print(f"Train Tars:    {TRAIN_TARS}")
    print(f"Validation:    {VAL_TARS}")
    print(f"Batch size:   {args.batch_size} ({args.batch_size // 3} images per cell)")
    print(f"Sampling:     {args.sampling}")
    print(f"Epochs:       {EPOCHS}")
    print(f"Workers:      {NUM_WORKERS}")
    print(f"LR:           {LR}")

    if DEVICE == "cuda":
        print(
            f"GPU:          "
            f"{torch.cuda.get_device_name(0)}"
        )

    print("=" * 60)


    # ========================================================
    # DATASET
    # ========================================================

    train_folder = os.path.join(EXTRACTED_DIR, "train")
    val_folder = os.path.join(EXTRACTED_DIR, "validation")

    if args.train_dir:
        train_folder, val_folder = args.train_dir, args.val_dir
        if os.path.realpath(train_folder) == os.path.realpath(val_folder):
            raise ValueError("Training and validation roots must be different.")

    if args.skip_extract or args.train_dir:
        print("Skipping extraction. Using existing datasets.")

        if not os.path.isdir(train_folder):
            raise FileNotFoundError(f"Missing training directory: {train_folder}")

        if not os.path.isdir(val_folder):
            raise FileNotFoundError(f"Missing validation directory: {val_folder}")

    else:
        print("Extracting datasets...")

        train_folder = extract_archives(
            TRAIN_TARS,
            train_folder,
        )

        val_folder = extract_archives(
            VAL_TARS,
            val_folder,
        )

    train_dataset = FolderTileDataset(
        image_dir=train_folder,
        image_size=IMAGE_SIZE,
        cache_in_ram=args.cache_in_ram,
    )

    val_dataset = FolderTileDataset(
        image_dir=val_folder,
        image_size=IMAGE_SIZE,
        cache_in_ram=args.cache_in_ram,
    )

    print()
    print(f"Training samples:   {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")


    # ========================================================
    # DATALOADER
    # ========================================================

    train_sampler = GridBatchSampler(train_dataset, args.batch_size, args.sampling, SEED)
    val_sampler = GridBatchSampler(val_dataset, args.batch_size, args.sampling, SEED + 100_000)
    loader_options = dict(
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )
    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, **loader_options)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, **loader_options)

    print(f"Training batches:   {len(train_loader):,}")
    print(f"Validation batches: {len(val_loader):,}")


    # ========================================================
    # MODEL
    # ========================================================

    model = TileTransformerEncoder(

        embed_dim=EMBED_DIM,

        num_layers=NUM_LAYERS,

        num_heads=NUM_HEADS,

        out_dim=OUT_DIM,

        max_tokens=4096,

    ).to(DEVICE)


    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )


    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LR,

        weight_decay=WEIGHT_DECAY,
    )


    # ========================================================
    # AMP
    # ========================================================

    use_amp = DEVICE == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )


    # ========================================================
    # TEST FIRST BATCH
    # ========================================================

    print()
    print("Testing data pipeline...")

    first_batch = next(iter(train_loader))

    print(f"Image batch shape: {first_batch[0].shape}")
    del first_batch

    print("Data pipeline OK.")

    print()
    print("=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch)
        retrieval = RunningRetrieval()

        model.train()

        running_loss = 0.0
        total_pairs = 0
        batch_count = 0


        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{EPOCHS}",
            leave=True,
        )

        # ---------------------------------------------------------
        # PERFORMANCE PROFILING
        # ---------------------------------------------------------
        data_wait_total = 0.0
        h2d_total = 0.0
        gpu_total = 0.0
        iteration_total = 0.0

        # This timestamp is intentionally BEFORE asking DataLoader
        # for the next batch.
        last_iteration_end = time.perf_counter()

        for batch in progress:

            iteration_start = time.perf_counter()
            data_wait = iteration_start - last_iteration_end
            # Dataset returns:
            #
            # image
            # path
            # lat
            # lon
            # angle
            # height
            # azimut

            h2d_start = time.perf_counter()
            v1 = batch[0].to(
                DEVICE,
                non_blocking=True,
            )

            lat = batch[2].to(
                device=DEVICE,
                dtype=torch.float32,
                non_blocking=True,
            )

            lon = batch[3].to(
                device=DEVICE,
                dtype=torch.float32,
                non_blocking=True,
            )

            azimut = batch[6].to(
                device=DEVICE,
                dtype=torch.float32,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True,
            )

            if DEVICE == "cuda":
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                gpu_start.record()
            else:
                gpu_cpu_start = time.perf_counter()

            h2d_time = time.perf_counter() - h2d_start
            # =================================================
            # FORWARD
            # =================================================

            with torch.amp.autocast(
                device_type="cuda",
                enabled=use_amp,
            ):

                embeddings = model(v1)

                loss = batch_metadata_loss(
                    embeddings=embeddings,
                    lat=lat,
                    lon=lon,
                    azimut=azimut,
                    margin=MARGIN,
                )


            # =================================================
            # BACKWARD
            # =================================================

            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

            if DEVICE == "cuda":
                gpu_end.record()
                torch.cuda.synchronize()
                gpu_time = gpu_start.elapsed_time(gpu_end) / 1000.0
            else:
                gpu_time = time.perf_counter() - gpu_cpu_start

            # =================================================
            # METRICS
            # =================================================

            n = embeddings.size(0)
            num_pairs = n * (n - 1) // 2

            running_loss += loss.item() * num_pairs
            total_pairs += num_pairs

            batch_count += 1
            retrieval.update(embeddings, batch[2], batch[3], batch[6])

            iteration_end = time.perf_counter()
            iteration_time = iteration_end - iteration_start

            data_wait_total += data_wait
            h2d_total += h2d_time
            gpu_total += gpu_time
            iteration_total += data_wait + iteration_time

            # IMPORTANT: batch_count has already been incremented above
            avg_loss = running_loss / max(total_pairs, 1)

            avg_data_wait = data_wait_total / batch_count
            avg_h2d = h2d_total / batch_count
            avg_gpu = gpu_total / batch_count
            avg_total = iteration_total / batch_count

            gpu_fraction = (
                100.0 * avg_gpu / avg_total
                if avg_total > 0
                else 0.0
            )

            progress.set_postfix(
                train_loss=f"{avg_loss:.6f}",
                data=f"{avg_data_wait * 1000:.0f}ms",
                h2d=f"{avg_h2d * 1000:.0f}ms",
                gpu=f"{avg_gpu * 1000:.0f}ms",
                gpu_work=f"{gpu_fraction:.0f}%",
                best_val=(
                    f"{best_val_loss:.6f}"
                    if best_val_loss != float("inf")
                    else "N/A"
                ),
                no_improve=(
                    f"{epochs_without_improvement}/"
                    f"{EARLY_STOPPING_PATIENCE}"
                ),
                **retrieval.postfix(),
            )

            # MUST be the final thing in this batch iteration
            last_iteration_end = time.perf_counter()


        # ====================================================
        # EPOCH RESULTS
        # ====================================================

        if total_pairs == 0:
            raise RuntimeError("Training produced no image pairs.")

        train_loss = running_loss / total_pairs

        val_loss = validate(
            model=model,
            loader=val_loader,
            margin=MARGIN,
        )
        
        print()

        print(
            f"Epoch {epoch:4d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f}"
        )


        # ====================================================
        # BEST CHECKPOINT
        # ====================================================

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            best_path = os.path.join(
                checkpoint_dir,
                "best.pt",
            )

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
            )

            print(
                f"New best validation loss: "
                f"{best_val_loss:.6f} "
                f"-> saved {best_path}"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"No validation improvement for "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE} epochs"
            )

        # ====================================================
        # EPOCH CHECKPOINT
        # ====================================================

        checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch:04d}.pt")
        save_checkpoint(checkpoint_path, model, optimizer, epoch, train_loss, val_loss)
        print(f"Saved checkpoint: {checkpoint_path}")

        # ====================================================
        # EARLY STOPPING
        # ====================================================

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print()
            print("=" * 60)
            print("EARLY STOPPING")
            print("=" * 60)

            print(
                f"No improvement for "
                f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
            )

            print(
                f"Best validation loss: "
                f"{best_val_loss:.6f}"
            )

            print(
                f"Stopped at epoch {epoch}."
            )

            break

    # ========================================================
    # FINAL MODEL
    # ========================================================

    final_path = os.path.join(
        checkpoint_dir,
        "final.pt",
    )

    save_checkpoint(
        final_path,
        model,
        optimizer,
        epoch,
        train_loss,
        val_loss,
    )


    print()
    print("=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print(
        f"Final checkpoint: {final_path}"
    )

    print(
        f"Best validation loss: {best_val_loss:.6f}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train()