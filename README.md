# Multi-Camera Person Detection and Re-Identification 👁️🔍

*Client: E-Mart (Seoul, South Korea) | Sep 2024 – Dec 2024*

A computer vision project focused on developing a multi-camera Person Re-Identification (Re-ID) pipeline to estimate unique customer counts across synchronized retail CCTV camera views.

## 📌 Overview
In large retail environments like E-Mart, tracking unique customer journeys across multiple non-overlapping CCTV cameras is highly challenging due to occlusions, varying lighting, and changes in pose. This project tackles the open-world Re-ID problem by building a custom, annotated dataset from raw CCTV footage and deploying a deep learning-based Re-ID model to accurately match individuals across different camera feeds.

## 🗄️ Dataset Construction (Real-world CCTV)
To train and evaluate the model on domain-specific data, I led the creation of a large-scale custom dataset:
* **Raw Data Collection:** Extracted synchronized frames from real E-Mart store CCTV cameras.
* **Annotation Process:** Labeled **8,000+ real-world images** manually using **CVAT**.
* **COCO Format:** The dataset includes bounding boxes, instance IDs (names), and fine-grained attributes such as gender, occlusion flags, and rotation. 
*(Note: A snippet of the dataset is provided in `data/sample_annotations_coco.json` to demonstrate the labeling structure.)*

## 🧠 Model Architecture & Pipeline
The core of the project relies on deep feature representation learning and metric learning to compute similarities between detected persons.
* **Feature Extractor:** Utilized a pre-trained **ResNet18** architecture as the backbone to extract high-dimensional semantic feature vectors from cropped pedestrian images.
* **Metric Learning:** Applied **Cosine Similarity** to compare feature embeddings extracted from different camera views.
* **Pipeline Execution:** 1. Load pedestrian crops from the dataloader.
  2. Extract embeddings via the ResNet18 model.
  3. Compute pairwise cosine similarities across the gallery and query sets.
  4. Classify matches using dynamic thresholding.

## 📊 Evaluation & Metrics
To quantitatively evaluate the Re-ID model's performance on the custom dataset, I implemented custom evaluation logic:
* **Mean Average Precision (mAP):** Calculated Precision and Recall across various similarity thresholds to compute the mAP, a standard metric for Re-ID ranking and retrieval tasks.
* **Confusion Matrix Components:** Tracked True Positives (TP), False Positives (FP), and False Negatives (FN) to fine-tune the matching threshold.

## 🛠 Tech Stack
* **Language:** Python
* **Deep Learning Framework:** PyTorch, Torchvision
* **Data Processing & Evaluation:** NumPy, Scikit-learn, PIL
* **Annotation Tool:** CVAT (Computer Vision Annotation Tool), COCO JSON format

## 💡 Key Takeaways & Impact
This project provided hands-on experience in the entire lifecycle of a computer vision project—from messy, real-world data collection and rigorous annotation to deep learning feature extraction and evaluation. The pipeline successfully estimated unique customer counts, providing valuable retail analytics and proving the feasibility of deploying deep Re-ID networks in commercial environments.
