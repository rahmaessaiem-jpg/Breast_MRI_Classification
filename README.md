# Breast MRI Classification Using Deep Learning

## 1. Project Overview

This project focuses on the automatic classification of breast MRI images into four ACR categories: ACR2, ACR3, ACR4 and ACR5 using Deep Learning techniques.

The objective is to develop and compare different deep learning approaches, evaluate their performance and integrate the selected model into an interactive web application.

The application allows users to upload breast MRI images, obtain a predicted ACR category, visualize the associated class probabilities and explore a Grad-CAM heatmap.

## 2. Project Objectives

- Explore and analyze a breast MRI dataset.
- Prepare and preprocess MRI images.
- Develop and compare three deep learning approaches.
- Evaluate model performance using classification metrics.
- Analyze classification errors and model limitations.
- Apply Grad-CAM for visual interpretability.
- Develop an interactive application using Streamlit.
- Ensure reproducibility and documentation of experiments.

## 3. Dataset

The project uses an anonymized breast MRI dataset organized into four categories:

- ACR2
- ACR3
- ACR4
- ACR5

The images are grayscale MRI acquisitions associated with different patients.

### Preprocessing

The preprocessing pipeline includes:

- Loading MRI images in grayscale.
- Resizing images to 224 × 224 pixels.
- Preparing three input channels using different MRI acquisition phases:
  - W0: Original pre-contrast image.
  - W2 − W0: Early contrast difference.
  - W7 − W2: Later contrast difference.
- Normalizing pixel values.
- Preparing patient-level training, validation and test partitions.
- Applying data augmentation during training.


## 4. Deep Learning Approaches

Three approaches were implemented and compared.

### 4.1 CNN From Scratch

A custom Convolutional Neural Network was developed and trained from scratch to classify MRI images into the four ACR categories.

### 4.2 ResNet18 Frozen

A pretrained ResNet18 architecture was used as a feature extractor. Its pretrained feature extraction layers were frozen, while a new classification head was trained for the four categories.

### 4.3 ResNet18 Attention MIL

An Attention-based Multiple Instance Learning approach was implemented using ResNet18.

Instead of treating every MRI slice independently, the model aggregates information from multiple slices belonging to the same breast using an attention mechanism.

This was the selected model for the interactive application.

## 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Macro-F1
- Weighted-F1
- Confusion Matrix
- Training and validation loss curves
- Training and validation accuracy curves

The experiments also include an analysis of class imbalance, classification errors and model generalization.

## 6. Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was integrated to visualize image regions that influence the model's predictions.

The generated heatmaps provide an approximate visual explanation of model behavior.

These visualizations do not represent validated lesion localization and should be interpreted cautiously.

## 7. Interactive Application

The application was developed using Streamlit.

### Main Features

- Upload MRI images corresponding to W0, W2 and W7 phases.
- Display the selected images.
- Predict the ACR category.
- Display probability scores for all four categories.
- Generate a Grad-CAM visualization.
- Present the results through an interactive interface.

The application loads previously trained model weights. Training is not required when running the application.

## 8. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| CNN Architecture | ResNet18 |
| Image Processing | Pillow, NumPy |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib |
| Evaluation | Scikit-learn |
| Web Application | Streamlit |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |

## 9. Project Structure

```text
Breast-MRI-Classification/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   └── pink_ribbon.png
│
├── models/
│   ├── resnet18_attention_mil_fold0.pt
│   ├── resnet18_attention_mil_fold1.pt
│   ├── resnet18_attention_mil_fold2.pt
│   ├── resnet18_attention_mil_fold3.pt
│   └── resnet18_attention_mil_fold4.pt
│
├── notebooks/
│   └── breast_mri_classification.ipynb
│
├── app.py
├── mri_model.py
├── requirements.txt
└── README.md
```

## 10. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Visual Studio Code .

### Step 1: Clone the Repository

```bash
git clone https://github.com/rahmaessaiem-jpg/Breast_MRI_Classification.git
cd Breast-MRI-Classification
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate
```


### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 11. Five-Fold Models and Their Use in the Application

### 11.1 Why Five Models?

To improve the evaluation and reliability of the classification approach, we used **5-Fold Cross-Validation** during training.

The dataset is divided into five subsets, called *folds*. Five training runs are performed. In each run:
- Four folds are used for training.
- One fold is used for validation.
- The validation fold changes in each run.

This process allows the model to be evaluated on different subsets of the data.

The data is split at the **patient level**, ensuring that images belonging to the same patient remain in the same fold. This helps prevent data leakage.

### 11.2 Saved Model Files

Each training run produces a trained model whose weights are saved separately in a `.pt` file.

For the selected ResNet18 Attention MIL architecture, the five saved models are:

```text
models/
├── resnet18_attention_mil_fold0.pt
├── resnet18_attention_mil_fold1.pt
├── resnet18_attention_mil_fold2.pt
├── resnet18_attention_mil_fold3.pt
└── resnet18_attention_mil_fold4.pt
```

These files represent five instances of the **same architecture**, trained using different training subsets. They are not five different models or architectures.

### 11.3 How Are the Models Used in the Application?

When the user uploads an MRI examination, the application first applies the required preprocessing steps to prepare the input.

The five trained models then independently analyze the same input and generate probability scores for the four ACR categories:

- ACR2
- ACR3
- ACR4
- ACR5

The application combines their outputs by calculating the average probability for each category.

The category with the highest average probability is selected as the final prediction.

The prediction workflow can be summarized as follows:

```text
                  MRI Input
                      |
              Image Preprocessing
                      |
          ---------------------------
          |     |     |     |       |
        Fold 0 Fold 1 Fold 2 Fold 3 Fold 4
          |     |     |     |       |
          ---------------------------
                      |
          Average Class Probabilities
                      |
              Final Prediction
                      |
          ACR2 | ACR3 | ACR4 | ACR5
```

### 11.4 Why Combine Five Models?

Using the five trained models allows the application to combine predictions obtained from different training subsets rather than relying on a single model.

This approach can reduce dependence on one particular training split and may provide more stable predictions. However, it does not guarantee better accuracy, and the final performance still depends on the quality of the trained models and the dataset.

**Note:** The five-fold models are used together as an ensemble during application inference. No additional training is performed when the user uploads an MRI examination.


## 12. Experimental Documentation

The experiments include the comparison of three classification approaches, their configurations, evaluation metrics and observations.

Detailed experimental results, learning curves, confusion matrices and model comparisons are available in the technical report and the Jupyter Notebook:

[View the experimental notebook](notebooks/breast_mri_classification.ipynb)
## 13. Limitations

The project has several limitations:

- The dataset contains a limited number of patients.
- The distribution of images across ACR categories is imbalanced.
- Classification performance remains limited.
- Some Grad-CAM visualizations highlight regions outside the expected breast tissue.
- The model requires further evaluation on larger and more diverse datasets.

The application is therefore intended exclusively for academic experimentation.


## 14. Authors

**Project:** Breast MRI Classification Using Deep Learning

**Academic Year:** 2026–2027

**Authors:** Rahma Essaiem

---

*This project was developed for academic and educational purposes only. It is not a medical diagnostic system.*