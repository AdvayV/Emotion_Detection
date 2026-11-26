# Generate training datasets

Run these commands from the repository root in a Python 3.10 or newer
environment. Each generator writes fixed train, validation and test splits,
a dataset card and a SHA-256 audit for the combined CSV.

```sh
python -m pip install -e .
python -c "from training.synthetic_phrases import save_dataset; save_dataset('data/training/synthetic_hinglish_8000')"
python -c "from training.multilingual_data import save_multilingual; save_multilingual('data/training/multilingual_bootstrap_v1')"
```

| Generated folder | Training rows | Validation rows | Synthetic test rows |
| --- | ---: | ---: | ---: |
| `data/training/synthetic_hinglish_8000` | 8,000 | 1,000 | 1,000 |
| `data/training/multilingual_bootstrap_v1` | 16,000 | 2,000 | 2,000 |

Use `all_splits.csv` as trainer input to retain the fixed partitions.
The bilingual bootstrap also writes separate Hindi-English and English-French
files. Keep revised datasets in a new versioned folder. Use the
[dataset guide](../README.md) for provenance and evidence limits or the
[Colab guide](../../colab/README.md) to build a training package.
