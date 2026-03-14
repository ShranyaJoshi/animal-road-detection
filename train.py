"""
train.py — YOLOv8 Training with PAUSE and RESUME support.

HOW IT WORKS:
    Training is split into small chunks (CHUNK_EPOCHS per run).
    Each chunk saves weights to:  models/animal_detect/weights/last.pt

    ► First run   → starts training from scratch
    ► Next runs   → automatically detects last.pt and RESUMES from there
    ► Ctrl+C      → stops cleanly after the current chunk finishes saving

USAGE:
    python train.py            ← start or resume training
    python train.py --reset    ← delete saved progress and start fresh

EXAMPLE WORKFLOW (total 20 epochs, chunk = 5):
    Run 1:  trains epochs 1–5   → saves checkpoint
    Run 2:  resumes  epochs 6–10 → saves checkpoint
    Run 3:  resumes  epochs 11–15
    Run 4:  resumes  epochs 16–20  → DONE ✅
"""

import os
import sys
import glob
import shutil
import argparse
from ultralytics import YOLO

# ==============================================================
#  EDIT THIS: path to your final_dataset folder
# ==============================================================
dataset_path = r"E:\Animal_Detection\animal_dataset"
# Windows example:  dataset_path = r"D:\aminal_detectaion\final_dataset"
# Linux/Mac:        dataset_path = "/home/yourname/final_dataset"
# ==============================================================

# Path to dataset.yaml inside the dataset folder
DATA_YAML = os.path.join(dataset_path, "data.yaml")

# ==============================================================
#  TRAINING SETTINGS
# ==============================================================
TOTAL_EPOCHS = 50    # total epochs you want to train overall
CHUNK_EPOCHS = 1      # epochs per run (chunk size) — train in this many at a time
                        # Example: TOTAL=20, CHUNK=5 → 4 runs to finish
IMAGE_SIZE   = 320  #40 standard | 416 faster | 320 fastest
BATCH_SIZE   = 8       # keep small for CPU (2 or 4)
WORKERS      = 2        # parallel data loaders

OUTPUT_DIR   = "models"
RUN_NAME     = "animal_detect"
# ==============================================================

# Paths derived from settings
WEIGHTS_DIR    = os.path.join(OUTPUT_DIR, RUN_NAME, "weights")
LAST_PT        = os.path.join(WEIGHTS_DIR, "last.pt")
BEST_PT        = os.path.join(WEIGHTS_DIR, "best.pt")
PROGRESS_FILE  = os.path.join(OUTPUT_DIR, RUN_NAME, "epochs_done.txt")


# ─────────────────────────────────────────────────────────────
#  Helper: read how many epochs are already done
# ─────────────────────────────────────────────────────────────
def get_epochs_done():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                return int(f.read().strip())
        except Exception:
            pass
    return 0


def save_epochs_done(n):
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    with open(PROGRESS_FILE, "w") as f:
        f.write(str(n))


# ─────────────────────────────────────────────────────────────
#  Helper: banner
# ─────────────────────────────────────────────────────────────
def banner(msg):
    print("\n" + "=" * 60)
    print(f"  {msg}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
#  Main training logic
# ─────────────────────────────────────────────────────────────
def train(reset=False):

    # ── Reset option ──────────────────────────────────────────
    if reset:
        run_dir = os.path.join(OUTPUT_DIR, RUN_NAME)
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
            print(f"[INFO] Deleted saved progress at: {run_dir}")
        else:
            print("[INFO] No saved progress found. Starting fresh anyway.")

    # ── Verify dataset ────────────────────────────────────────
    if not os.path.exists(DATA_YAML):
        print(f"\n[ERROR] dataset.yaml not found at: {DATA_YAML}")
        print("        Set 'dataset_path' correctly at the top of train.py")
        return

    # ── Check progress ────────────────────────────────────────
    epochs_done = get_epochs_done()
    epochs_left = TOTAL_EPOCHS - epochs_done

    banner("Animal Road Detection — Training")
    print(f"  Dataset    : {DATA_YAML}")
    print(f"  Total      : {TOTAL_EPOCHS} epochs")
    print(f"  Done so far: {epochs_done} epochs")
    print(f"  Remaining  : {epochs_left} epochs")
    print(f"  This chunk : {min(CHUNK_EPOCHS, epochs_left)} epochs")
    print(f"  Image size : {IMAGE_SIZE}")
    print(f"  Batch size : {BATCH_SIZE}")

    if epochs_done >= TOTAL_EPOCHS:
        banner("Training already complete!")
        print(f"  Best weights: {BEST_PT}")
        print(f"\n  To retrain from scratch run:")
        print(f"      python train.py --reset")
        return

    # ── Decide: fresh start or resume ─────────────────────────
    resume_training = os.path.exists(LAST_PT) and epochs_done > 0

    if resume_training:
        print(f"\n[INFO] Resuming from checkpoint: {LAST_PT}")
        model = YOLO(LAST_PT)
    else:
        print(f"\n[INFO] Starting fresh with: yolov8n.pt")
        model = YOLO("yolov8n.pt")   # downloads automatically on first use

    # ── How many epochs to run this chunk ─────────────────────
    this_chunk = min(CHUNK_EPOCHS, epochs_left)

    print(f"\n[INFO] Training {this_chunk} epoch(s) now "
          f"(epochs {epochs_done + 1} → {epochs_done + this_chunk} of {TOTAL_EPOCHS})")
    print("[INFO] Press Ctrl+C to stop — progress will be saved.\n")

    try:
        results = model.train(
            data     = DATA_YAML,
            epochs   = this_chunk,      # only train this chunk
            imgsz    = IMAGE_SIZE,
            batch    = BATCH_SIZE,
            name     = RUN_NAME,
            project  = OUTPUT_DIR,
            device   = "cpu",
            workers  = WORKERS,
            resume   = resume_training, # True = continue from last.pt internals
            exist_ok = True,            # don't create animal_detect2, animal_detect3…
            verbose  = True,
            patience = 0,               # disable early stopping for chunk training
            fraction = 0.1
        )

        # ── Save progress ──────────────────────────────────────
        new_total = epochs_done + this_chunk
        save_epochs_done(new_total)

        banner(f"Chunk complete! {new_total} / {TOTAL_EPOCHS} epochs done.")
        print(f"  Checkpoint : {LAST_PT}")
        print(f"  Best so far: {BEST_PT}")

        if new_total >= TOTAL_EPOCHS:
            banner("ALL EPOCHS COMPLETE! Training finished.")
            print(f"  Final best weights: {BEST_PT}")
            print(f"\n  Now run the web app:")
            print(f"      python app.py")
        else:
            remaining = TOTAL_EPOCHS - new_total
            print(f"\n  {remaining} epoch(s) still remaining.")
            print(f"  Run again to continue:")
            print(f"      python train.py")

    except KeyboardInterrupt:
        # ── Ctrl+C was pressed ────────────────────────────────
        print("\n\n[INFO] Ctrl+C detected — saving progress…")

        # YOLOv8 saves last.pt automatically on interrupt, but
        # we only count epochs that actually completed.
        # Read the results file if available to get actual count.
        completed_in_chunk = 0
        results_csv = os.path.join(OUTPUT_DIR, RUN_NAME, "results.csv")
        if os.path.exists(results_csv):
            try:
                with open(results_csv, "r") as f:
                    lines = [l for l in f.readlines() if l.strip()]
                # subtract header line; each data line = 1 epoch
                completed_in_chunk = max(0, len(lines) - 1 - epochs_done)
            except Exception:
                completed_in_chunk = 0

        saved_total = epochs_done + completed_in_chunk
        save_epochs_done(saved_total)

        print(f"[INFO] Progress saved: {saved_total} / {TOTAL_EPOCHS} epochs done.")
        if os.path.exists(LAST_PT):
            print(f"[INFO] Checkpoint    : {LAST_PT}")
        print(f"\n  Resume anytime by running:")
        print(f"      python train.py\n")


# ─────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 chunk training with resume")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete saved progress and start training from scratch"
    )
    args = parser.parse_args()
    train(reset=args.reset)
