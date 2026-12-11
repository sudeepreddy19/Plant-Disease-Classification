# Plant Disease Classification Using Deep Learning and Transfer Learning

A five-class plant leaf disease classification project using **MobileNetV2** with ImageNet-pretrained weights. The notebook downloads the PlantVillage dataset, cleans and splits the selected classes, trains a classification head, fine-tunes the backbone, and evaluates the selected model on an untouched test set.

## Project Overview

The project classifies leaf images into the following five categories:

1. Tomato — Early blight
2. Tomato — Septoria leaf spot
3. Tomato — Bacterial spot
4. Tomato — Healthy
5. Potato — Early blight

The model uses transfer learning rather than training a CNN from scratch. MobileNetV2 is first used as a frozen feature extractor, then its final layers are fine-tuned with a smaller learning rate.

## Dataset

- **Dataset:** PlantVillage
- **Kaggle dataset:** [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Source classes selected:** 5
- **Images before cleaning:** 7,489
- **Images after cleaning:** 7,483
- **Split:** 70% training, 15% validation, 15% testing
- **Random seed:** 42

The notebook downloads the dataset using `kagglehub`, with a direct-download fallback. It checks image readability, removes exact duplicate images, removes files that have identical content but conflicting class labels, and verifies that image paths and content hashes do not overlap between the data splits.

### Class distribution before cleaning

| Class | Images | Percentage |
|---|---:|---:|
| Tomato — Early blight | 1,000 | 13.35% |
| Tomato — Septoria leaf spot | 1,771 | 23.65% |
| Tomato — Bacterial spot | 2,127 | 28.40% |
| Tomato — Healthy | 1,591 | 21.24% |
| Potato — Early blight | 1,000 | 13.35% |
| **Total** | **7,489** | **100%** |

The original five-class subset is imbalanced, with a largest-to-smallest class ratio of approximately **2.13:1**. The notebook uses stratified splitting to preserve class proportions. Class weighting is implemented as an optional setting but is disabled by default.

## Model Architecture

```text
Input image (224 × 224 × 3)
        |
Data augmentation (training only)
        |
MobileNetV2 preprocessing
        |
MobileNetV2 (ImageNet pretrained)
        |
Global Average Pooling
        |
Dropout (0.3)
        |
Dense layer (5 units, Softmax)
        |
Predicted class probabilities
```

### Training strategy

**Stage 1 — Frozen backbone**
- Load MobileNetV2 with ImageNet weights and remove its original classification head.
- Freeze the MobileNetV2 backbone.
- Train the Global Average Pooling, Dropout, and Dense classification head.
- Use Adam with an initial learning rate of `0.001`.
- Train for up to 12 epochs, with early stopping, learning-rate reduction, and best-checkpoint saving.

**Stage 2 — Fine-tuning**
- Unfreeze the final portion of the MobileNetV2 backbone (the notebook selects the final 30 layers; Batch Normalization layers remain frozen).
- Recompile using Adam with a learning rate of `0.00001`.
- Train for up to 8 additional epochs.
- Save the best checkpoint based on validation loss.

The notebook compares the best frozen-backbone and fine-tuned checkpoints using validation data only. The test set is held back until final evaluation.

## Image Preprocessing

- Images are decoded as RGB and resized to **224 × 224**.
- Training-only augmentation includes random horizontal flipping, rotation, and zoom.
- Pixel values are scaled to the range expected by MobileNetV2 (`[-1, 1]`).
- Validation and test images are not augmented.
- Batch size: `32`.

## Results

The fine-tuned MobileNetV2 model was selected based on validation loss and then evaluated on the untouched test set.

### Test-set comparison

| Model | Test accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| MobileNetV2 — frozen backbone | 93.05% | 0.9253 | 0.9285 |
| MobileNetV2 — fine-tuned | **96.53%** | **0.9637** | **0.9649** |

### Final model metrics

| Metric | Score |
|---|---:|
| Accuracy | **96.53%** |
| Macro precision | 0.9679 |
| Macro recall | 0.9606 |
| Macro F1-score | **0.9637** |
| Weighted precision | 0.9652 |
| Weighted recall | 0.9653 |
| Weighted F1-score | **0.9649** |

### Per-class test performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Tomato — Early blight | 0.9706 | 0.8800 | 0.9231 |
| Tomato — Septoria leaf spot | 0.9358 | 0.9323 | 0.9341 |
| Tomato — Bacterial spot | 0.9723 | 0.9906 | 0.9814 |
| Tomato — Healthy | 0.9675 | 1.0000 | 0.9835 |
| Potato — Early blight | 0.9934 | 1.0000 | 0.9967 |

The macro and weighted F1-scores are close, indicating broadly similar performance across the five classes in this test split. Tomato Early blight has the lowest class-wise F1-score and recall.

## Evaluation and Analysis

The notebook includes:
- Class-distribution analysis.
- Sample image inspection and image-channel statistics.
- Training and validation accuracy/loss curves.
- Frozen-versus-fine-tuned model comparison.
- Accuracy, precision, recall, and F1-score.
- Classification report.
- Raw and normalized confusion matrices.
- Analysis of common classification errors, particularly between Tomato Early blight and Tomato Septoria leaf spot.
- A prediction demonstration that displays the input image and its top-k class probabilities.

## Installation and Execution

The notebook is designed to run in **Google Colab**. A GPU runtime is recommended.

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Plant_Disease_Classification.ipynb`.
3. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
4. Run the notebook cells from top to bottom.
5. Allow the notebook to download and prepare the PlantVillage dataset.
6. Review the evaluation results and generated output files.

The notebook installs `kagglehub` and `reportlab` itself. The remaining libraries used include TensorFlow/Keras, NumPy, Pandas, Matplotlib, Seaborn, Pillow, scikit-learn, and SciPy. Google Colab generally provides most of these packages; install any missing dependency if running in another environment.

## Prediction on a New Leaf Image

After the notebook has trained and selected `final_model`, use the provided `predict_leaf()` function:

```python
result = predict_leaf("/path/to/leaf_image.jpg", top_k=3)
print(result)
```

The function returns the predicted class, its confidence, and the top-k class probabilities. It also displays the image and probability chart by default.

To load a saved Keras model in a new session, first make sure the model file is available, then use:

```python
import tensorflow as tf

model = tf.keras.models.load_model("best_finetuned.keras")
```

Use the notebook's `predict_leaf()` preprocessing pipeline when making predictions so that images are resized and processed consistently with training.

## Generated Outputs

The notebook writes evaluation artifacts under `/content/Plant_Disease_Classification/`, including items such as:

- `class_distribution.png`
- `finetuning_performance.png`
- `confusion_matrix.png`
- `normalized_confusion_matrix.png`
- `results_summary.csv`
- `best_finetuned.keras`
- Misclassification-analysis artifacts, where generated by the notebook

The initial frozen-backbone checkpoint is saved separately as `/content/best_initial.keras`.

## Limitations

- PlantVillage images are captured in relatively controlled conditions. Performance on real farm images may be lower due to different lighting, backgrounds, camera quality, occlusion, and multiple or overlapping symptoms.
- The project covers only the five selected classes, not every plant or disease in PlantVillage.
- Exact duplicate images are removed, but visually near-duplicate images may still occur across splits and could inflate evaluation scores.
- Evaluation uses one stratified random split; cross-validation and confidence intervals are not included.
- A high test score on this dataset should not be interpreted as a guarantee of reliable field diagnosis. Predictions should be treated as decision support, not a substitute for expert agricultural assessment.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- Transfer Learning and Fine-Tuning
- NumPy and Pandas
- Matplotlib and Seaborn
- scikit-learn
- Pillow
- SciPy
- KaggleHub

## Repository Structure

```text
.
├── Plant_Disease_Classification.ipynb
├── README.md
└── (generated model files, plots, and evaluation results)
```

---

**Note:** Reported metrics are from the executed notebook output and correspond to its particular cleaned dataset and stratified split.
