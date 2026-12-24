# Brain Tumor MRI Classification with Deep Learning

**Team:** Mohamed Abdelazim, Ahmed Nabil, Mohamed Sherif

---

## 1. Abstract

We built a deep learning model that looks at a brain MRI image and decides which of four classes it belongs to: glioma, meningioma, pituitary tumor, or healthy. The model uses transfer learning: a MobileNetV2 network pretrained on ImageNet, with a small classification head trained on top and the last layers fine-tuned afterwards. On a test set of 990 images that the model never saw during training or tuning, it reaches **92.7% accuracy** and a macro F1-score of **0.92**. The weakest class is meningioma (F1 0.85), which the model most often confuses with glioma and pituitary tumors. This report describes the data, the method, the results, and the limits of what the model can be trusted to do.

## 2. Introduction

Brain tumors are usually diagnosed from MRI scans, and reading them takes a trained radiologist. Different tumor types look different, but the differences can be subtle, so a tool that gives a fast second opinion is a natural application for image classification. Our goal was not to replace a doctor. It was to learn how far a modest, well-prepared pipeline can go on this problem, and to understand where it fails.

The goals of the project:

1. Prepare a clean, leak-free train, validation and test split from a public MRI dataset.
2. Train a classifier that separates four classes.
3. Evaluate it honestly on unseen data, including its mistakes.
4. Provide a simple function that predicts the class of a new MRI image.

## 3. Dataset

We used the public Kaggle dataset **Brain Tumor MRI Scans** (`rm1000/brain-tumor-mri-scans`).

| Class | Images |
|---|---|
| Glioma | 1,621 |
| Meningioma | 1,645 |
| Pituitary | 1,757 |
| Healthy | 2,000 |
| **Total** | **7,023** |

![Images per class](images/01_class_distribution.png)

The classes are reasonably balanced, so we did not need class weights or resampling.

![Sample scans from each class](images/02_sample_scans.png)

### 3.1 What we found while exploring the data

- **Mixed image sizes.** 4,742 images are 512x512, but the rest vary (225x225, 630x630, 236x236, 201x251 and others). All images are RGB.
- **Duplicates.** By hashing the file contents we found **426 exact duplicate images**. If duplicates land in both the training and test sets, the test score is inflated because the model is graded on images it has already seen. We removed all of them, leaving **6,597 unique images**.
- **Mixed appearance.** Scans differ in orientation (axial, sagittal, coronal) and contrast. Some images in the healthy class look like CT slices instead of MRI.

## 4. Method

### 4.1 Data split

The deduplicated images were split with stratification, so every set keeps the same class proportions:

| Set | Images | Purpose |
|---|---|---|
| Train | 4,765 | learning the weights |
| Validation | 842 | early stopping and learning-rate control |
| Test | 990 | final evaluation, used once at the end |

The random seed is fixed (42), so the split can be reproduced.

### 4.2 Preprocessing

Every image is decoded, converted to 3 channels, and resized to **224x224** with padding, so the aspect ratio is kept and the scan is not stretched. Pixel values are then scaled by the MobileNetV2 preprocessing function inside the model itself, which means the same preprocessing is applied automatically at prediction time.

### 4.3 Model architecture

We used **transfer learning**. Training a convolutional network from scratch on about 5,000 images would be slow and would overfit quickly. MobileNetV2, already trained on ImageNet, has learned general visual features such as edges and textures, which we can reuse.

| Part | Details |
|---|---|
| Augmentation (training only) | random horizontal flip, small rotation (up to about 18 degrees), zoom up to 10% |
| Backbone | MobileNetV2, ImageNet weights, no top |
| Pooling | global average pooling |
| Regularization | dropout 0.3 |
| Output | dense layer with 4 units, softmax |

The full model has 2,263,108 parameters. Only 5,124 of them (the final layer) are trained in the first phase.

### 4.4 Training in two phases

**Phase 1, train the head.** The backbone is frozen. We train the new layers with Adam at a learning rate of 1e-3. Early stopping watches the validation loss (patience 3, best weights restored) and the learning rate is halved when the validation loss stops improving. Training stopped after 8 epochs.

![Phase 1 training curves](images/03_training_head.png)

**Phase 2, fine-tuning.** We unfroze the last 40 layers of MobileNetV2 and trained them together with the head at a much smaller learning rate (1e-5), so the pretrained features are adjusted gently and not destroyed. Training stopped after 6 epochs, and the best epoch (validation accuracy 93.8%, validation loss 0.183) was restored.

![Fine-tuning curves](images/04_training_finetune.png)

Fine-tuning clearly helped: validation accuracy rose from about 0.90 at the end of phase 1 to 0.94. Training accuracy kept climbing to 96.7% while validation accuracy flattened around 92 to 94%. That gap shows mild overfitting, which early stopping kept under control.

## 5. Results

All numbers in this section come from the **test set of 990 images**, which was not used for training, validation, early stopping or any tuning decision.

### 5.1 Overall performance

| Metric | Value |
|---|---|
| Accuracy | **92.7%** (918 of 990 correct) |
| Macro F1-score | 0.92 |
| Weighted F1-score | 0.93 |
| Misclassified | 72 |

### 5.2 Per-class performance

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| Glioma | 0.96 | 0.89 | 0.92 | 243 |
| Healthy | 0.97 | 0.97 | 0.97 | 256 |
| Meningioma | 0.84 | 0.86 | 0.85 | 230 |
| Pituitary | 0.94 | 0.98 | 0.96 | 261 |

### 5.3 Confusion matrix

![Confusion matrix](images/05_confusion_matrix.png)

|  | Pred. glioma | Pred. healthy | Pred. meningioma | Pred. pituitary |
|---|---|---|---|---|
| **True glioma** | 216 | 0 | 27 | 0 |
| **True healthy** | 1 | 248 | 7 | 0 |
| **True meningioma** | 9 | 7 | 197 | 17 |
| **True pituitary** | 0 | 1 | 3 | 257 |

### 5.4 Discussion

- **Healthy and pituitary scans are recognized best.** Healthy has 8 errors out of 256 and pituitary only 4 out of 261.
- **Meningioma is the hardest class.** 27 gliomas were labeled meningioma and 17 meningiomas were labeled pituitary. Meningiomas and gliomas can look alike on a single slice, and a meningioma near the base of the skull can sit close to the pituitary region.
- **Missing a tumor is rare.** Only 8 of 256 healthy scans were flagged as tumors, and only 8 of 734 tumor scans were called healthy. Most of the errors are between tumor types, not between tumor and no tumor.

### 5.5 Looking at the mistakes

![Misclassified test scans](images/06_misclassified.png)

Many of the errors are on slices where the tumor is small, off-center, or seen from an unusual angle (for example sagittal or coronal views). A few "healthy" images look like CT slices, which hints that the data is not perfectly uniform.

## 6. Prediction on a new image

The notebook contains a function, `predict_mri(path)`. It applies the same preprocessing as training, runs the model, and shows the scan with a probability bar for each class.

![Prediction demo](images/07_prediction_demo.png)

In the demo, a random test scan with the real label *pituitary* was predicted as pituitary with 99.7% confidence.

## 7. Limitations

We want to be clear about what these results do and do not show.

- **This is a student project, not a medical device.** It must not be used to diagnose anyone.
- **The split is by image, not by patient.** The dataset does not say which images come from the same person. Neighboring slices of one patient may appear in both train and test, which would make the test score somewhat optimistic. We removed exact duplicates, but not near-duplicates.
- **Single dataset.** We did not test on scans from other hospitals or scanners, where performance would likely be lower.
- **One run.** Results come from a single training run with a fixed seed, so we cannot give confidence intervals.
- **No tumor localization.** The model gives a class for the whole image, without showing where the tumor is.
- **Mixed-modality data.** Some healthy-class images look like CT slices, so the model may partly learn modality differences instead of anatomy.

## 8. Future work

- Split by patient (if the metadata becomes available) and test on an external dataset.
- Try larger backbones such as EfficientNet or ResNet, which may improve meningioma recall.
- Add Grad-CAM heatmaps so a user can see which region the model is using.
- Run several seeds or cross-validation to report a confidence interval.
- Build a small web demo where a user uploads an image.

## 9. Conclusion

Starting from a public dataset of about 7,000 MRI images, we cleaned the data, removed duplicates to avoid leakage, and trained a MobileNetV2 transfer-learning model in two phases. It classifies four brain MRI categories with 92.7% test accuracy and a macro F1 of 0.92, and it rarely confuses a tumor with a healthy scan. The main weakness is telling meningioma apart from glioma and pituitary tumors. With patient-level splitting, external validation and explainability tools, this could be developed further, but in its current form it is a learning project and not a clinical tool.

## 10. How to reproduce

```
pip install -r requirements.txt
jupyter notebook brain_tumor.ipynb
```

Run the notebook from top to bottom. The dataset is downloaded automatically with `kagglehub`. The trained model is also saved in `models/brain_tumor_model.keras`.

## 11. Team

- Mohamed Abdelazim
- Ahmed Nabil
- Mohamed Sherif

## 12. Repository

https://github.com/Mezo-2006/brain-tumor
