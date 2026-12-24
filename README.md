# Brain Tumor MRI Classification

Classifies brain MRI scans into **glioma, meningioma, pituitary tumor or healthy** using transfer learning (MobileNetV2).

**Test accuracy: 92.7%** (990 unseen images, macro F1 0.92).

**Team:** Mohamed Abdelazim, Ahmed Nabil, Mohamed Sherif

## Contents

| File | What it is |
|---|---|
| `brain_tumor.ipynb` | the full notebook: data checks, training, evaluation, prediction on a new image |
| `REPORT.md` / `REPORT.pdf` | the project report |
| `models/brain_tumor_model.keras` | the trained model |
| `images/` | figures used in the report |
| `kaggle.py` | small script that downloads the dataset |

## Run it

```
pip install -r requirements.txt
jupyter notebook brain_tumor.ipynb
```

The dataset ([Brain Tumor MRI Scans on Kaggle](https://www.kaggle.com/datasets/rm1000/brain-tumor-mri-scans)) is downloaded automatically with `kagglehub`.

## Disclaimer

This is a student project for learning. It is not a medical device and must not be used for diagnosis.
