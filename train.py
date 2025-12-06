import os
import time
import shutil
import argparse
import logging
import numpy as np
import pandas as pd
import torch
try:
    import swanlab
except ImportError:
    swanlab = None

from omegaconf import OmegaConf

from utils.logger_utils import get_logger
from utils.misc_utils import seed_everything
from engine.callbacks import EarlyStopping
from dataset.dataset_utils import create_dataset_df, create_folds

from model.model_utils import get_model
from optimizer.optimizer_utils import get_optimizer, get_scheduler
from dataset.dataset import create_dataloader
from engine import get_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D Segmentation Model")

    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config file"
    )

    parser.add_argument(
        "-e", "--exp_name",
        type=str,
        default="default_experiment",
        help="Experiment name"
    )

    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="Comma-separated GPU index, e.g., 0 or 0,1"
    )

    parser.add_argument(
        "-d", "--debug",
        action="store_true",
        help="Run in debug mode"
    )

    return parser.parse_args()


def main():
    cli_args = parse_args()
    config = OmegaConf.load(os.path.abspath(cli_args.config))

    config.exp_name = cli_args.exp_name
    config.gpu = cli_args.gpu
    config.debug = cli_args.debug

    args = config
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.debug:
        args.training.max_epochs = 1
        args.dataset.n_fold = 2
        args.dataset.batch_size = 2
        fake_img = os.path.abspath("fake_data/images")
        fake_lbl = os.path.abspath("fake_data/labels")
        if os.path.exists(fake_img):
            args.dataset.images_dir = fake_img
            args.dataset.labels_dir = fake_lbl
            args.dataset.volume_size = [64, 64, 64]

    start_time = time.time()

    output_path = os.path.join(os.path.abspath(args.exp_dir), args.exp_name)
    os.makedirs(output_path, exist_ok=True)

    dst_dir = os.path.join(output_path, "source_backup")
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)

    source_path = os.path.abspath(args.source)
    if os.path.exists(source_path):
        shutil.copytree(
            source_path, dst_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "outputs", "experiment")
        )

    logger = get_logger(args, output_path)
    seed_everything(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🚀 Experiment: {args.exp_name} | 🌱 Seed: {args.seed} | Device: {device} | GPU: {args.gpu}")

    images_dir = os.path.abspath(args.dataset.images_dir)
    labels_dir = os.path.abspath(args.dataset.labels_dir)
    logger.info(f"🖼️ Images: {images_dir}")
    logger.info(f"🏷️ Labels: {labels_dir}")

    # Get extensions from config
    img_exts = getattr(args.dataset, "img_exts", None)
    lbl_exts = getattr(args.dataset, "lbl_exts", None)
    
    # CSV Data Loading
    csv_path = getattr(args.dataset, "csv_path", None)
    if csv_path and os.path.exists(csv_path):
        logger.info(f"📋 Loading dataset from CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        # If CSV is used, column names must match config
        img_col = getattr(args.dataset, "image_col", "image_path")
        lbl_col = getattr(args.dataset, "label_col", "label_path")
        if img_col not in df.columns or lbl_col not in df.columns:
             raise ValueError(f"CSV must contain columns '{img_col}' and '{lbl_col}'")
    else:
        # Scan directories
        logger.info(f"🖼️ Images: {images_dir}")
        logger.info(f"🏷️ Labels: {labels_dir}")
        df = create_dataset_df(images_dir, labels_dir, img_exts=img_exts, lbl_exts=lbl_exts)
        
        # create_dataset_df returns 'image_path' and 'label_path'
        # If config specifies different names, we should rename them to match what dataset expects
        target_img_col = getattr(args.dataset, "image_col", "image_path")
        target_lbl_col = getattr(args.dataset, "label_col", "label_path")
        
        if target_img_col != "image_path":
            df = df.rename(columns={"image_path": target_img_col})
        if target_lbl_col != "label_path":
            df = df.rename(columns={"label_path": target_lbl_col})

    if "fold" not in df.columns:
        df = create_folds(df, n_fold=args.dataset.n_fold, seed=args.seed)

    csv_save_path = os.path.join(output_path, "data_folds.csv")
    df.to_csv(csv_save_path, index=False)
    logger.info(f"💾 Data saved to {csv_save_path}")

    best_scores = []

    for fold in range(args.dataset.n_fold):
        logger.info(f"\n===== 🧩 Fold {fold+1}/{args.dataset.n_fold} =====")

        if swanlab:
            run_name = f"{args.exp_name}_fold{fold+1}"
            swanlab.init(
                project="VES3D",
                name=run_name,
                config=OmegaConf.to_container(args, resolve=True)
            )

        train_df = df[df["fold"] != fold].reset_index(drop=True)
        valid_df = df[df["fold"] == fold].reset_index(drop=True)

        # ---- Create DataLoaders ----
        train_loader = create_dataloader(
            args=args,
            dataframe=train_df,
            shuffle=True,
            logger=logger
        )

        valid_loader = create_dataloader(
            args=args,
            dataframe=valid_df,
            shuffle=False,
            logger=logger
        )


        logger.info(f"📦 Train: {len(train_df)}, 🔍 Val: {len(valid_df)}")

        model = get_model(args)
        model = model.to(device)

        optimizer = get_optimizer(args, model)
        scheduler = get_scheduler(args, optimizer)

        early_stop = EarlyStopping(
            patience=10,
            delta=1e-4,
            logger=logger,
            metric="score"
        )

        best_score = -float("inf")
        best_model_path = os.path.join(output_path, f"best_model_fold{fold+1}.pth")

        # Get Trainer based on task
        train_fn, val_fn = get_trainer(args.task)

        for epoch in range(1, args.training.max_epochs + 1):
            train_loss, train_score = train_fn(
                args, model, train_loader, optimizer, device, epoch, scheduler
            )

            val_loss, val_score = val_fn(
                args, model, valid_loader, device, epoch
            )

            logger.info(
                f"[Fold {fold+1}][Epoch {epoch}] "
                f"🟢 Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
                f"🔵 Val Loss: {val_loss:.4f} | Val Score: {val_score:.4f}"
            )

            if args.swanlab:
                swanlab.log({
                    "fold": fold + 1,
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "train/score": train_score,
                    "val/loss": val_loss,
                    "val/score": val_score,
                    "lr": optimizer.param_groups[0]["lr"]
                })

            early_stop(val_score, epoch)
            if early_stop.early_stop:
                logger.info(f"🛑 Early stopping at epoch {epoch}")
                break

            if val_score > best_score:
                best_score = val_score
                torch.save(model.state_dict(), best_model_path)
                logger.info(f"✨ Best model updated @ epoch {epoch} score={best_score:.5f}")

        logger.info(f"🏁 Fold {fold+1} best score={best_score:.4f}")
        best_scores.append(best_score)

        if args.swanlab:
            swanlab.finish()

    mean_score = np.mean(best_scores)
    std_score = np.std(best_scores)

    logger.info("\n===== 📊 Final K-Fold Results =====")
    for i, s in enumerate(best_scores):
        logger.info(f"Fold {i+1}: {s:.4f}")
    logger.info(f"🏆 Mean Score = {mean_score:.4f} ± {std_score:.4f}")

    res_df = pd.DataFrame({"fold": range(1, args.dataset.n_fold + 1), "score": best_scores})
    res_df.to_csv(os.path.join(output_path, "cross_validation_results.csv"), index=False)

    total_time = time.time() - start_time
    logger.info(f"⏱️ Total training time: {total_time/3600:.2f} hours")


if __name__ == "__main__":
    main()
