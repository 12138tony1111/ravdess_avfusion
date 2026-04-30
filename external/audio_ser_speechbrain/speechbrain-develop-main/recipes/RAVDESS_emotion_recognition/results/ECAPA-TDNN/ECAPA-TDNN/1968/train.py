#!/usr/bin/env python3
"""
RAVDESS Speech Emotion Recognition — Training Script.

8-class clip-level SER using ECAPA-TDNN + Fbank features.
Adapted from recipes/IEMOCAP/emotion_recognition/train.py.

Key differences from IEMOCAP recipe:
  • Fixed label_id mapping (no CategoricalEncoder) — label ordering never changes.
  • 8 output classes instead of 4.
  • Best checkpoint selected by *maximum validation UAR* (Unweighted Average Recall),
    not minimum classification error.
  • Accumulates per-sample predictions for UAR computation at epoch end.

Usage
-----
  cd C:/Users/NannanLi/Desktop/speechbrain-develop
  conda activate ser_env
  python recipes/RAVDESS_emotion_recognition/train.py ^
      recipes/RAVDESS_emotion_recognition/hparams/train_ravdess.yaml

Authors
-------
  Adapted for RAVDESS 8-class SER by project team, 2024.
  Original IEMOCAP recipe by Pierre-Yves Yanni 2021.
"""

import os
import sys

# Ensure the local repo's speechbrain is found before any installed version.
# This is needed when running the script as `python recipes/…/train.py`
# because Python sets sys.path[0] to the script's own directory, not the
# repo root, so the local speechbrain/ package would be missed otherwise.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml

import speechbrain as sb


# ---------------------------------------------------------------------------
# Label constants  (single source of truth — must match label_map.json)
# ---------------------------------------------------------------------------
ID_TO_LABEL_NAME = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprise",
}
NUM_CLASSES = 8


# ---------------------------------------------------------------------------
# UAR helper
# ---------------------------------------------------------------------------

def compute_uar(preds: torch.Tensor, labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> float:
    """Compute Unweighted Average Recall (UAR = macro recall).

    Parameters
    ----------
    preds : 1-D LongTensor of predicted class indices.
    labels : 1-D LongTensor of ground-truth class indices.
    num_classes : total number of classes.

    Returns
    -------
    float in [0, 1].
    """
    recalls = []
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:
            recalls.append((preds[mask] == c).float().mean().item())
    if not recalls:
        return 0.0
    return sum(recalls) / len(recalls)


# ---------------------------------------------------------------------------
# Brain class
# ---------------------------------------------------------------------------

class RavdessEmoBrain(sb.Brain):
    """SpeechBrain Brain for RAVDESS 8-class SER."""

    # ------------------------------------------------------------------ #
    # Forward pass
    # ------------------------------------------------------------------ #
    def compute_forward(self, batch, stage):
        """Fbank → mean-var norm → ECAPA-TDNN → Classifier.

        Returns
        -------
        outputs : torch.Tensor, shape [batch, 1, out_n_neurons]
            Raw cosine-similarity logits from Classifier.
        """
        batch = batch.to(self.device)
        wavs, lens = batch.sig

        feats = self.modules.compute_features(wavs)
        feats = self.modules.mean_var_norm(feats, lens)

        # embedding_model output: [batch, 1, 96]
        embeddings = self.modules.embedding_model(feats, lens)
        # classifier output: [batch, 1, out_n_neurons]
        outputs = self.modules.classifier(embeddings)
        return outputs

    # ------------------------------------------------------------------ #
    # Loss + metric accumulation
    # ------------------------------------------------------------------ #
    def compute_objectives(self, predictions, batch, stage):
        """Cross-entropy-style loss + accumulate predictions for UAR."""
        _, lens = batch.sig
        # label_id_encoded shape: [batch, 1]
        label_id, _ = batch.label_id_encoded

        loss = self.hparams.compute_cost(predictions, label_id, lens)

        if stage != sb.Stage.TRAIN:
            # squeeze to [batch]
            pred_ids  = torch.argmax(predictions.squeeze(1), dim=-1)
            true_ids  = label_id.squeeze(1)
            self._stage_preds.append(pred_ids.detach().cpu())
            self._stage_labels.append(true_ids.detach().cpu())

        return loss

    # ------------------------------------------------------------------ #
    # Stage lifecycle
    # ------------------------------------------------------------------ #
    def on_fit_batch_end(self, batch, outputs, loss, should_step):
        """Step CyclicLRScheduler after each gradient update."""
        if should_step:
            self.hparams.lr_annealing.on_batch_end(self.optimizer)

    def on_stage_start(self, stage, epoch=None):
        """Initialise per-epoch accumulators."""
        self.loss_metric = sb.utils.metric_stats.MetricStats(
            metric=sb.nnet.losses.nll_loss
        )
        if stage != sb.Stage.TRAIN:
            self._stage_preds  = []
            self._stage_labels = []

    def on_stage_end(self, stage, stage_loss, epoch=None):
        """Compute metrics, log, and (for VALID) save best checkpoint."""

        if stage == sb.Stage.TRAIN:
            self.train_loss = stage_loss
            return

        # Compute accuracy and UAR from accumulated predictions
        all_preds  = torch.cat(self._stage_preds)   # [N]
        all_labels = torch.cat(self._stage_labels)  # [N]

        acc = (all_preds == all_labels).float().mean().item()
        uar = compute_uar(all_preds, all_labels, self.hparams.out_n_neurons)

        stats = {"loss": stage_loss, "acc": acc, "uar": uar}

        if stage == sb.Stage.VALID:
            # CyclicLRScheduler updates LR per-batch in on_fit_batch_end;
            # read the current value from the optimizer for logging only.
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.hparams.train_logger.log_stats(
                {"Epoch": epoch, "lr": current_lr},
                train_stats={"loss": self.train_loss},
                valid_stats=stats,
            )

            # Save checkpoint; keep only the one with the highest UAR.
            is_new_best = stats["uar"] > getattr(self, "_best_val_uar", 0.0)
            self.checkpointer.save_and_keep_only(
                meta=stats, max_keys=["uar"]
            )
            if is_new_best:
                self._best_val_uar = stats["uar"]
                print(
                    f"  [BEST] New best checkpoint  "
                    f"epoch={epoch}  val_uar={stats['uar']:.4f}  val_acc={stats['acc']:.4f}"
                )

        elif stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                {"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stats,
            )
            # Print confusion matrix to stdout for quick inspection
            _print_confusion_matrix(all_preds, all_labels)


# ---------------------------------------------------------------------------
# Confusion matrix helper (stdout only; full export is in evaluate.py)
# ---------------------------------------------------------------------------

def _print_confusion_matrix(preds: torch.Tensor, labels: torch.Tensor):
    """Print a simple ASCII confusion matrix to stdout."""
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for p, t in zip(preds.tolist(), labels.tolist()):
        cm[t][p] += 1

    header = "True\\Pred  " + "  ".join(f"{i:3d}" for i in range(NUM_CLASSES))
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(header)
    for i in range(NUM_CLASSES):
        row = f"  {ID_TO_LABEL_NAME[i]:9s}  " + "  ".join(f"{cm[i][j]:3d}" for j in range(NUM_CLASSES))
        print(row)
    print()


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def dataio_prep(hparams):
    """Build DynamicItemDatasets from the JSON manifests.

    The label_id field in the manifest is a pre-computed integer
    (0-indexed, fixed order).  We do NOT use CategoricalEncoder so that
    the label ordering is always identical to metadata/label_map.json.
    """

    @sb.utils.data_pipeline.takes("wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline(wav):
        sig = sb.dataio.dataio.read_audio(wav)
        # read_audio returns (T,) for mono or (T, C) for multi-channel.
        # A handful of RAVDESS files are stereo; downmix to mono so that
        # all tensors in a batch have the same number of dimensions.
        if sig.ndim == 2:
            sig = sig.mean(dim=1)
        return sig

    @sb.utils.data_pipeline.takes("label_id")
    @sb.utils.data_pipeline.provides("label_id", "label_id_encoded")
    def label_pipeline(label_id):
        # label_id from JSON is an int; wrap in a 1-element LongTensor
        yield label_id
        yield torch.LongTensor([label_id])

    datasets = {}
    data_info = {
        "train": hparams["train_annotation"],
        "valid": hparams["valid_annotation"],
        "test":  hparams["test_annotation"],
    }
    for split, json_path in data_info.items():
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"Manifest not found: {json_path}\n"
                "Please run prepare_ravdess.py first."
            )
        datasets[split] = sb.dataio.dataset.DynamicItemDataset.from_json(
            json_path=json_path,
            dynamic_items=[audio_pipeline, label_pipeline],
            output_keys=["id", "sig", "label_id_encoded"],
        )

    return datasets


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    sb.utils.distributed.ddp_init_group(run_opts)

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Report device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"[INFO] Device : GPU — {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] Device : CPU (no CUDA GPU detected — training will be slower)")
    print(f"[INFO] Epochs : {hparams['number_of_epochs']}  (override: --number_of_epochs N)")

    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Build datasets (manifests must already exist)
    datasets = dataio_prep(hparams)

    emo_brain = RavdessEmoBrain(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    # ── Training ──────────────────────────────────────────────────────────
    emo_brain.fit(
        epoch_counter=emo_brain.hparams.epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs=hparams["dataloader_options"],
        valid_loader_kwargs=hparams["dataloader_options"],
    )

    # ── Test evaluation (loads best checkpoint by max UAR) ────────────────
    emo_brain.evaluate(
        test_set=datasets["test"],
        max_key="uar",
        test_loader_kwargs=hparams["dataloader_options"],
    )
