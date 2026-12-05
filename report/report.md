
# AgriVision AI Assistant – Dataset Preprocessing & EDA Report

## 1. Introduction

This report documents the Exploratory Data Analysis (EDA) and data preprocessing performed for the AgriVision AI Assistant project.

The project uses the PlantVillage dataset to develop a deep learning model capable of classifying healthy and diseased plant leaves across multiple plant species.

The main objective of this stage is to understand the dataset, inspect its structure, identify the available classes, encode categorical labels, and prepare the data for CNN model training.

**Dataset:** PlantVillage Dataset  
**Source:** [Kaggle – PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset?resource=download)

## 2. Dataset Overview

The dataset contains images of healthy and diseased plant leaves organized into separate class folders.

During the initial dataset inspection, the following results were obtained:

| Dataset Information | Result |
|---|---:|
| Total Images | 54,305 |
| Total Classes | 38 |
| Image Format | RGB |
| Dataset Type | Image Classification |
| Target Variable | label |
| Image Path Column | image_path |

### Dataset Sample

The dataset is organized into folders, where each folder represents a specific plant disease or healthy plant category.

<!-- Add your dataset sample images here -->

![PlantVillage Dataset Samples](images/dataset-samples.png)

## 3. Initial Data Inspection

The dataset was scanned to collect image paths and their corresponding labels.

Each image was represented using two main columns:

- `image_path`: Stores the location of each image.
- `label`: Stores the corresponding plant disease or healthy class.

### Initial DataFrame Output

| | image_path | label |
|---:|---|---|
| 0 | Apple___Apple_scab/... | Apple___Apple_scab |
| 1 | Apple___Apple_scab/... | Apple___Apple_scab |
| 2 | Apple___Apple_scab/... | Apple___Apple_scab |
| 3 | Apple___Apple_scab/... | Apple___Apple_scab |
| 4 | Apple___Apple_scab/... | Apple___Apple_scab |

The initial inspection confirmed that image paths and their corresponding labels were successfully collected.

## 4. Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset distribution and identify the different plant categories.

The main focus was to inspect the number of images and the distribution of classes.

### 4.1 Dataset Class Distribution

The dataset contains 38 different classes representing healthy and diseased plant leaves.

<!-- Add your first EDA chart here -->

![Dataset Class Distribution](images/class-distribution.png)

This visualization helps identify how images are distributed across the available plant disease categories.

### 4.2 Dataset Distribution Visualization

A second visualization was created to further inspect the dataset and understand its class distribution.

<!-- Add your second EDA chart here -->

![Dataset Distribution Analysis](images/analysis.png)

These visualizations help understand the dataset before applying preprocessing and training the CNN model.

![Datset Simple Image](images/dataset-samples.png)
## 5. Label Encoding

Machine learning models require numerical labels instead of text-based categories.

To convert the original class names into numerical values, Scikit-learn's `LabelEncoder` was used.

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["label_encoded"] = encoder.fit_transform(df["label"])
```

### Label Mapping

The encoding process generated 38 numerical classes, from 0 to 37.

| Numerical Label | Class |
|---:|---|
| 0 | Apple___Apple_scab |
| 1 | Apple___Black_rot |
| 2 | Apple___Cedar_apple_rust |
| 3 | Apple___healthy |
| 4 | Blueberry___healthy |
| 5 | Cherry_(including_sour)___Powdery_mildew |
| 6 | Cherry_(including_sour)___healthy |
| 7 | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot |
| 8 | Corn_(maize)___Common_rust_ |
| 9 | Corn_(maize)___Northern_Leaf_Blight |
| 10 | Corn_(maize)___healthy |
| 11 | Grape___Black_rot |
| 12 | Grape___Esca_(Black_Measles) |
| 13 | Grape___Leaf_blight_(Isariopsis_Leaf_Spot) |
| 14 | Grape___healthy |
| 15 | Orange___Haunglongbing_(Citrus_greening) |
| 16 | Peach___Bacterial_spot |
| 17 | Peach___healthy |
| 18 | Pepper,_bell___Bacterial_spot |
| 19 | Pepper,_bell___healthy |
| 20 | Potato___Early_blight |
| 21 | Potato___Late_blight |
| 22 | Potato___healthy |
| 23 | Raspberry___healthy |
| 24 | Soybean___healthy |
| 25 | Squash___Powdery_mildew |
| 26 | Strawberry___Leaf_scorch |
| 27 | Strawberry___healthy |
| 28 | Tomato___Bacterial_spot |
| 29 | Tomato___Early_blight |
| 30 | Tomato___Late_blight |
| 31 | Tomato___Leaf_Mold |
| 32 | Tomato___Septoria_leaf_spot |
| 33 | Tomato___Spider_mites Two-spotted_spider_mite |
| 34 | Tomato___Target_Spot |
| 35 | Tomato___Tomato_Yellow_Leaf_Curl_Virus |
| 36 | Tomato___Tomato_mosaic_virus |
| 37 | Tomato___healthy |

## 6. Dataset Sampling

After label encoding, 5,000 images were randomly selected from the original dataset.

```python
df = df.sample(n=5000, random_state=42).reset_index(drop=True)
```

The `random_state=42` parameter ensures reproducibility of the sampling process.

The selected dataset was then divided into training, validation, and testing subsets.

## 7. Train, Validation, and Test Split

The dataset was divided using `train_test_split` with stratification.

The splitting process was performed in two stages:

1. 80% of the data was allocated for training and 20% for temporary data.
2. The temporary data was divided equally into validation and testing sets.

```python
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["label_encoded"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label_encoded"],
    random_state=42
)
```

### Final Dataset Split

| Dataset | Percentage | Number of Images |
|---|---:|---:|
| Training | 80% | 4,000 |
| Validation | 10% | 500 |
| Testing | 10% | 500 |
| **Total** | **100%** | **5,000** |

Stratified splitting was used to maintain the class distribution across the three subsets.

## 8. Image Preprocessing

Before feeding images into the CNN model, image transformations were applied using Torchvision.

```python
from torchvision import transforms

IMG_SIZE = (128, 128)

transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])
```

The preprocessing operations include:

1. Reading images using Pillow.
2. Converting images into RGB format.
3. Resizing images to 128 × 128 pixels.
4. Converting images into PyTorch tensors.

`transforms.ToTensor()` converts image pixel values into floating-point tensors with values between 0 and 1.

## 9. Dataset Preparation for PyTorch

A custom PyTorch Dataset class was implemented to load images and their corresponding numerical labels.

The dataset class handles:

- Image loading.
- Label extraction.
- Image transformations.
- Tensor conversion.

DataLoaders were created for training, validation, and testing.

**Batch Size:** 32

Training DataLoader uses shuffling, while validation and testing DataLoaders do not.

## 10. EDA and Preprocessing Summary

| Step | Result |
|---|---|
| Dataset Collection | 54,305 images |
| Class Identification | 38 classes |
| DataFrame Creation | image_path and label |
| Label Encoding | 0–37 |
| Dataset Sampling | 5,000 images |
| Training Data | 4,000 images |
| Validation Data | 500 images |
| Testing Data | 500 images |
| Image Resizing | 128 × 128 |
| Image Format | RGB |
| Tensor Conversion | PyTorch tensors |

## 11. Conclusion

The initial dataset analysis confirmed that the PlantVillage dataset contains 54,305 images across 38 plant disease and healthy leaf categories.

The preprocessing pipeline successfully collected image paths, extracted class labels, encoded categorical labels, selected 5,000 images, and divided the data into training, validation, and testing subsets.

The prepared dataset was then converted into PyTorch-compatible datasets and DataLoaders.

These steps established the foundation for training the CNN-based plant disease classification model used in AgriVision AI Assistant.

---

**Project:** AgriVision AI Assistant  
**Author:** Nisar Ahmad Zamani  
**Dataset:** PlantVillage Dataset  
**Framework:** PyTorch  
