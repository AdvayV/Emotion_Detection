# Files to upload to Google Colab

Generate the bilingual dataset using [the dataset guide](../data/training/README.md).
Then run from the project root:

```sh
python -m training.package_project --output work/colab-project
```

The command writes `PROJECT_TRAINING.ipynb` and `project_training.zip` to
`work/colab-project`. Upload the notebook and provide the ZIP when prompted.
Follow the [training guide](project_training/START_HERE.md).
The same notebook offers combined-language XLM-R and mBERT, Hindi-English
MuRIL, and a separate reviewed-data sarcasm job. Run one job per GPU session.
All full training and resume state stays in your Google Drive. The final cell
shows metrics and downloads an inference-only ZIP for safe local installation.

The bundled emotion data is synthetic. The sarcasm template contains headers
only; that job needs your own human-reviewed data. See ../GET_STARTED.md for
the complete sequence and ../IMPLEMENTATION_STATUS.md for remaining experiments.

## Optional advanced XLM-R learned emoji fusion

The [advanced guide](advanced_training/START_HERE.md) covers both the
[Colab notebook](advanced_training/TRAIN_ADVANCED.ipynb) and
[Kaggle notebook](advanced_training/TRAIN_ADVANCED_KAGGLE.ipynb). Build the
ZIP with `python -m training.package_advanced --output work/colab-advanced` after
generating the bilingual dataset. It trains a
learned emoji embedding and gate with XLM-R; it does not use hand-authored emoji
sentiment scores. Training runs on the selected GPU service, not on the project
laptop. The package contains source and data, but no trained fusion weights.

The default run uses the existing synthetic 16k/2k/2k emotion split and trains
emotion plus emoji fusion only. It does not establish an improvement over the
installed XLM-R, mBERT or MuRIL checkpoints. Context conditioning and the sarcasm
head stay disabled until suitable human-reviewed labels and group-safe splits are
provided. Human corrections retain synthetic origin; mixed-origin runs require
the explicit experimental synthetic-data opt-in.

After a completed GPU run, download the inference ZIP and install it from the
project root with `python -m training.install_checkpoint`. The new profile is
available only after export and installation. Existing trained checkpoints stay
available. For the evidence snapshot and limits, see the
[23 October report](../Documents%20for%20review/Review%20reports/23OctReview%20AdvayV%20KaavishG%20CD.docx).

The [xlmr_multilingual](xlmr_multilingual/START_HERE.md) folder remains an
alternative XLM-R-only workflow with shared or separate language models.

## Earlier Hindi-English experiment

Generate the [Hindi-English dataset](../data/training/README.md) and build the
original upload package from the project root:

```sh
python -m training.package_synthetic --output-dir work/colab_ready_8000
```

Open `work/colab_ready_8000/START_HERE.md` for the Colab steps. The upload ZIP
is `work/colab_ready_8000.zip`.
The builder checks the working dataset audit and keeps the same partitions.
Generated labels remain experimental and need independent human evaluation.

`research_source/emotion_cloud_source.zip` is a **different** source-only bundle
for `../notebooks/train_emotion_pilot.ipynb`. That route still requires separately
reviewed research data and an approved audit; it is not the current ready-to-train
synthetic package.

The obsolete upload ZIP and original Colab downloads were removed with approval;
`../archive/cleanup_manifest.json` records the cleanup. The current files above
remain available. Inference weights are installed under `../models`.
