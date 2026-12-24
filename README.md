# AI-Based Intelligent Skin Lesion Image Processing, Segmentation and Classification System

## Project Overview
An academic project combining Digital Image Processing, Machine Learning and Deep Learning to analyze skin lesion images.

## Dataset
- 206 original skin lesion images
- 119 melanoma images
- 87 non-melanoma images
- 206 corresponding contour masks

## Technologies
- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- TensorFlow / Keras
- Scikit-learn
- Streamlit

## Implemented Techniques
- Image preprocessing and enhancement
- Frequency domain analysis
- Thresholding and edge detection
- Morphological operations
- Shape, colour and texture feature extraction

## Models
- Random Forest Classification
- U-Net Segmentation

## Evaluation Results

### Random Forest
- Accuracy: 76.19%
- Precision: 73.33%
- Recall: 91.67%
- F1 Score: 81.48%
- ROC-AUC: 85.19%

### U-Net
- IoU: 48.87%
- Dice: 58.61%
- Pixel Accuracy: 97.84%

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Limitations
- Limited dataset size
- Imbalanced classes
- Segmentation performance requires improvement
- Models are not clinically validated

## Disclaimer
This is an academic research prototype, not a medical diagnostic tool. It must not be used to make medical decisions.
