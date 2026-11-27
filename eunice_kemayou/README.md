# OCR Pipeline - Handwritten Text Recognition

## Environment

- **Python**: 3.13.5
- **OS**: Windows 10 Pro (10.0.19045)
- **Hardware**: Intel CPU only (no GPU), 8 GB RAM

## Installation

```bash
pip install -r requirements.txt
```

## Pipeline

The final submission uses [doctr](https://github.com/mindee/doctr) for OCR:

- **Detection**: `db_mobilenet_v3_large` (fast MobileNet-based text detection)
- **Recognition**: `crnn_vgg16_bn` (CTC-based, single forward pass)
- **Preprocessing**: CLAHE contrast enhancement (clipLimit=2.0)
- **Post-processing**: symspellpy spell correction (edit distance 2)

A second model, [TrOCR](https://huggingface.co/microsoft/trocr-small-handwritten) (HuggingFace), was evaluated in the notebook for comparison.

## Usage

Evaluate on sample data:

```bash
python starter_kit/evaluate.py --submission my_submission/ --data sample/ --out results.json
```

Run on a single image:

```bash
python my_submission/predict.py path/to/image.png
```

## Results on Sample Data

| Metric          | Value       |
|-----------------|-------------|
| WER             | 49.09%      |
| CER             | 20.36%      |
| Median latency  | 16.12 s/page|
| Accuracy points | 0.55 / 30   |
| Speed points    | 8.78 / 10   |
| **Total**       | **9.33 / 40** |
