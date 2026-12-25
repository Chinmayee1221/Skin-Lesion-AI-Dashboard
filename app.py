
import streamlit as st
import gdown
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path
from math import pi, sqrt

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Skin Lesion AI Dashboard",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

MODEL_DIR = (
    BASE_DIR / "project_outputs" /
    "unet_results" / "saved_models"
)

UNET_PATH = MODEL_DIR / "skin_lesion_unet.keras"
RF_PATH = MODEL_DIR / "skin_lesion_random_forest.pkl"

# =====================================================
# =====================================================
# 2. LOAD TRAINED MODELS
# =====================================================

BASE_DIR = Path(__file__).parent

MODEL_DIR = (
    BASE_DIR / "project_outputs" /
    "unet_results" / "saved_models"
)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

UNET_PATH = MODEL_DIR / "skin_lesion_unet.keras"
RF_PATH = MODEL_DIR / "skin_lesion_random_forest.pkl"

DRIVE_FILE_ID = "10mmXYtzYq-T6kxegbbjGdYqVJYilKD_O"

@st.cache_resource
def load_models():

    # Download U-Net model from Google Drive if not available
    if not UNET_PATH.exists():
        gdown.download(
            id=DRIVE_FILE_ID,
            output=str(UNET_PATH),
            quiet=False
        )

    if not UNET_PATH.exists() or UNET_PATH.stat().st_size < 1000000:
        raise RuntimeError("U-Net model download failed.")

    if not RF_PATH.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {RF_PATH}"
        )

    unet = tf.keras.models.load_model(
        UNET_PATH,
        compile=False
    )

    rf = joblib.load(RF_PATH)

    return unet, rf

try:
    unet_model, rf_model = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"Model loading failed: {e}")

# 3. FEATURE NAMES
# =====================================================

FEATURE_NAMES = [
    "lesion_area",
    "lesion_area_percentage",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "extent",
    "equivalent_diameter",
    "solidity",
    "R_mean", "R_std",
    "G_mean", "G_std",
    "B_mean", "B_std",
    "H_mean", "H_std",
    "S_mean", "S_std",
    "V_mean", "V_std",
    "texture_contrast",
    "texture_homogeneity",
    "texture_energy",
    "texture_correlation"
]

# =====================================================
# 4. COMMON IMAGE FUNCTIONS
# =====================================================

def prepare_image(pil_image):
    image = pil_image.convert("RGB")
    image = image.resize((256, 256))
    rgb = np.array(image).astype(np.uint8)
    return rgb


def get_unet_prediction(rgb):
    image_float = rgb.astype(np.float32) / 255.0

    prediction = unet_model.predict(
        np.expand_dims(image_float, axis=0),
        verbose=0
    )

    probability = prediction[0, :, :, 0]
    mask = (probability > 0.5).astype(np.uint8)

    return probability, mask


def make_overlay(rgb, mask):
    overlay = rgb.copy().astype(np.float32)

    red = np.array([255, 0, 0], dtype=np.float32)

    overlay[mask > 0] = (
        0.6 * overlay[mask > 0] +
        0.4 * red
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


# =====================================================
# 5. FEATURE EXTRACTION
# Same definitions as Stage 5
# =====================================================

def extract_features(rgb, mask):

    # RGB to BGR for the original OpenCV feature pipeline
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    binary_mask = (mask > 0).astype(np.uint8)
    height, width = binary_mask.shape

    # ---------------- SHAPE FEATURES ----------------

    contours, _ = cv2.findContours(
        binary_mask * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        contour = max(contours, key=cv2.contourArea)

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        area_percentage = area / (height * width) * 100

        circularity = (
            4 * pi * area / (perimeter ** 2)
            if perimeter > 0 else 0
        )

        x, y, w, h = cv2.boundingRect(contour)

        aspect_ratio = w / h if h > 0 else 0
        extent = area / (w * h) if w * h > 0 else 0

        equivalent_diameter = (
            sqrt(4 * area / pi) if area > 0 else 0
        )

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        solidity = (
            area / hull_area if hull_area > 0 else 0
        )

    else:
        area = 0
        area_percentage = 0
        perimeter = 0
        circularity = 0
        aspect_ratio = 0
        extent = 0
        equivalent_diameter = 0
        solidity = 0

    # ---------------- COLOUR FEATURES ----------------

    rgb_pixels = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2RGB
    )[binary_mask > 0]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv[binary_mask > 0]

    if len(rgb_pixels) > 0:
        R_mean, R_std = (
            float(np.mean(rgb_pixels[:, 0])),
            float(np.std(rgb_pixels[:, 0]))
        )
        G_mean, G_std = (
            float(np.mean(rgb_pixels[:, 1])),
            float(np.std(rgb_pixels[:, 1]))
        )
        B_mean, B_std = (
            float(np.mean(rgb_pixels[:, 2])),
            float(np.std(rgb_pixels[:, 2]))
        )

        H_mean, H_std = (
            float(np.mean(hsv_pixels[:, 0])),
            float(np.std(hsv_pixels[:, 0]))
        )
        S_mean, S_std = (
            float(np.mean(hsv_pixels[:, 1])),
            float(np.std(hsv_pixels[:, 1]))
        )
        V_mean, V_std = (
            float(np.mean(hsv_pixels[:, 2])),
            float(np.std(hsv_pixels[:, 2]))
        )
    else:
        R_mean = R_std = 0
        G_mean = G_std = 0
        B_mean = B_std = 0
        H_mean = H_std = 0
        S_mean = S_std = 0
        V_mean = V_std = 0

    # ---------------- TEXTURE FEATURES ----------------

    gray = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2GRAY
    )

    quantized = (gray // 16).astype(np.uint8)

    # Horizontal adjacent pairs, both pixels inside mask
    valid = (
        (binary_mask[:, :-1] > 0) &
        (binary_mask[:, 1:] > 0)
    )

    left = quantized[:, :-1][valid]
    right = quantized[:, 1:][valid]

    glcm = np.zeros((16, 16), dtype=np.float64)

    for i, j in zip(left, right):
        glcm[i, j] += 1

    glcm = glcm + glcm.T

    total = glcm.sum()

    if total > 0:
        P = glcm / total

        i_grid, j_grid = np.indices((16, 16))
        difference = i_grid - j_grid

        texture_contrast = float(
            np.sum(P * difference ** 2)
        )

        texture_homogeneity = float(
            np.sum(P / (1 + np.abs(difference)))
        )

        texture_energy = float(
            np.sum(P ** 2)
        )

        px = P.sum(axis=1)
        py = P.sum(axis=0)

        values = np.arange(16)

        mean_x = np.sum(values * px)
        mean_y = np.sum(values * py)

        std_x = np.sqrt(
            np.sum(((values - mean_x) ** 2) * px)
        )
        std_y = np.sqrt(
            np.sum(((values - mean_y) ** 2) * py)
        )

        if std_x > 0 and std_y > 0:
            texture_correlation = float(
                np.sum(
                    P *
                    (i_grid - mean_x) *
                    (j_grid - mean_y)
                ) / (std_x * std_y)
            )
        else:
            texture_correlation = 0.0

    else:
        texture_contrast = 0.0
        texture_homogeneity = 0.0
        texture_energy = 0.0
        texture_correlation = 0.0

    features = [
        area,
        area_percentage,
        perimeter,
        circularity,
        aspect_ratio,
        extent,
        equivalent_diameter,
        solidity,
        R_mean, R_std,
        G_mean, G_std,
        B_mean, B_std,
        H_mean, H_std,
        S_mean, S_std,
        V_mean, V_std,
        texture_contrast,
        texture_homogeneity,
        texture_energy,
        texture_correlation
    ]

    return pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🔬 Skin Lesion AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset Analysis",
        "Image Preprocessing",
        "Frequency Analysis",
        "Classical Segmentation",
        "Feature Extraction",
        "U-Net Segmentation",
        "Random Forest Classification",
        "Model Evaluation",
        "About Project"
    ]
)

st.sidebar.divider()

if models_loaded:
    st.sidebar.success("Both trained models loaded")
else:
    st.sidebar.error("Model loading failed")
    st.sidebar.caption(str(model_error))

# =====================================================
# 7. HEADER
# =====================================================

st.title("🔬 Skin Lesion AI Analysis Dashboard")

st.caption(
    "AI-Based Intelligent Skin Lesion Image Processing, "
    "Segmentation and Classification System"
)

st.divider()


# =====================================================
# 8. OVERVIEW
# =====================================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "An integrated academic system demonstrating "
        "digital image processing, machine learning "
        "and deep learning for skin lesion image analysis."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Images", "206")
    c2.metric("Melanoma", "119")
    c3.metric("Non-Melanoma", "87")
    c4.metric("Extracted Features", "24")

    st.subheader("Dataset Class Distribution")

    fig, ax = plt.subplots()
    ax.pie(
        [119, 87],
        labels=["Melanoma", "Non-Melanoma"],
        autopct="%1.1f%%",
        startangle=90
    )
    ax.axis("equal")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Project Workflow")

    workflow = [
        "Dataset loading and verification",
        "Image preprocessing and enhancement",
        "Frequency-domain analysis",
        "Classical segmentation and morphology",
        "Feature extraction",
        "Random Forest classification",
        "U-Net segmentation",
        "Comparative model evaluation"
    ]

    for i, item in enumerate(workflow, 1):
        st.write(f"**{i}.** {item}")


# =====================================================
# 9. DATASET ANALYSIS
# =====================================================

elif page == "Dataset Analysis":

    st.header("Dataset Analysis")

    st.write("Dataset contains 206 original images and 206 masks.")

    df = pd.DataFrame({
        "Category": ["Melanoma", "Non-Melanoma"],
        "Images": [119, 87]
    })

    st.dataframe(df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.bar(df["Category"], df["Images"])
    ax.set_ylabel("Number of Images")
    ax.set_title("Dataset Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "All 206 original images have corresponding contour masks."
    )


# =====================================================
# 10. IMAGE UPLOAD
# =====================================================

elif page in [
    "Image Preprocessing",
    "Frequency Analysis",
    "Classical Segmentation",
    "Feature Extraction",
    "U-Net Segmentation",
    "Random Forest Classification"
]:

    st.header(page)

    uploaded_file = st.file_uploader(
        "Upload a skin lesion image",
        type=["jpg", "jpeg", "png"],
        key=page
    )

    if uploaded_file is None:
        st.info("Upload an image to begin analysis.")
    else:

        pil_image = Image.open(uploaded_file).convert("RGB")
        rgb = prepare_image(pil_image)

        gray = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2GRAY
        )

        bgr = cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        )

        if page == "Image Preprocessing":

            st.subheader("Original Image")

            c1, c2 = st.columns(2)
            c1.image(pil_image, caption="Uploaded Image",
                     use_column_width=True)
            c2.image(rgb, caption="Resized 256 × 256",
                     use_column_width=True)

            st.subheader("Colour Representations")

            hsv = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2HSV
            )

            c1, c2 = st.columns(2)
            c1.image(gray, caption="Grayscale")
            c2.image(hsv, caption="HSV Representation")

            st.subheader("Enhancement Techniques")

            equalized = cv2.equalizeHist(gray)

            clahe_obj = cv2.createCLAHE(
                clipLimit=2.0,
                tileGridSize=(8, 8)
            )
            clahe = clahe_obj.apply(gray)

            c1, c2 = st.columns(2)
            c1.image(equalized, caption="Histogram Equalization")
            c2.image(clahe, caption="CLAHE")

            st.subheader("Filtering Techniques")

            average = cv2.blur(gray, (5, 5))
            gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
            median = cv2.medianBlur(gray, 5)
            denoised = cv2.fastNlMeansDenoising(
                gray, None, 10, 7, 21
            )

            sharpen_kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            sharpened = cv2.filter2D(
                gray, -1, sharpen_kernel
            )

            images = [
                ("Average Filter", average),
                ("Gaussian Filter", gaussian),
                ("Median Filter", median),
                ("Denoising", denoised),
                ("Sharpening", sharpened)
            ]

            cols = st.columns(3)

            for i, (name, img) in enumerate(images):
                with cols[i % 3]:
                    st.image(img, caption=name)

        # =============================================
        # FREQUENCY ANALYSIS
        # =============================================

        elif page == "Frequency Analysis":

            st.subheader("Discrete Fourier Transform")

            dft = np.fft.fft2(gray)
            shifted = np.fft.fftshift(dft)

            magnitude = 20 * np.log1p(
                np.abs(shifted)
            )

            magnitude = cv2.normalize(
                magnitude, None, 0, 255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            st.image(
                magnitude,
                caption="Fourier Magnitude Spectrum"
            )

            rows, cols = gray.shape
            crow, ccol = rows // 2, cols // 2

            radius = st.slider(
                "Frequency filter radius",
                min_value=5,
                max_value=120,
                value=40
            )

            Y, X = np.ogrid[:rows, :cols]

            distance = np.sqrt(
                (X - ccol) ** 2 +
                (Y - crow) ** 2
            )

            low_mask = (
                distance <= radius
            ).astype(np.float32)

            high_mask = 1 - low_mask

            low_result = np.real(
                np.fft.ifft2(
                    np.fft.ifftshift(
                        shifted * low_mask
                    )
                )
            )

            high_result = np.real(
                np.fft.ifft2(
                    np.fft.ifftshift(
                        shifted * high_mask
                    )
                )
            )

            low_display = np.clip(
                low_result, 0, 255
            ).astype(np.uint8)

            high_display = cv2.normalize(
                high_result, None, 0, 255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            c1, c2 = st.columns(2)
            c1.image(low_display, caption="Low-Pass Filter")
            c2.image(high_display, caption="High-Pass Filter")

            mse = np.mean(
                (gray.astype(float) -
                 low_display.astype(float)) ** 2
            )

            psnr = (
                float("inf") if mse == 0
                else 10 * np.log10(255 ** 2 / mse)
            )

            c1, c2 = st.columns(2)
            c1.metric("Low-Pass MSE", f"{mse:.4f}")
            c2.metric("Low-Pass PSNR", f"{psnr:.2f} dB")

            st.caption(
                "Frequency filtering is demonstrated on the uploaded image. "
                "The displayed MSE and PSNR compare the low-pass result "
                "with the uploaded grayscale image."
            )

        # =============================================
        # CLASSICAL SEGMENTATION
        # =============================================

        elif page == "Classical Segmentation":

            st.subheader("Thresholding Techniques")

            _, binary = cv2.threshold(
                gray, 127, 255,
                cv2.THRESH_BINARY
            )

            _, otsu = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            adaptive = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )

            c1, c2, c3 = st.columns(3)
            c1.image(binary, caption="Binary Threshold")
            c2.image(otsu, caption="Otsu Threshold")
            c3.image(adaptive, caption="Adaptive Threshold")

            st.subheader("Edge Detection")

            canny = cv2.Canny(gray, 100, 200)

            sobel_x = cv2.Sobel(
                gray, cv2.CV_64F, 1, 0, ksize=3
            )
            sobel_y = cv2.Sobel(
                gray, cv2.CV_64F, 0, 1, ksize=3
            )

            sobel = cv2.magnitude(
                sobel_x, sobel_y
            )

            sobel = cv2.normalize(
                sobel, None, 0, 255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            c1, c2 = st.columns(2)
            c1.image(canny, caption="Canny Edges")
            c2.image(sobel, caption="Sobel Edges")

            st.subheader("Morphological Operations")

            _, otsu_mask = cv2.threshold(
                gray, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            kernel = np.ones((5, 5), np.uint8)

            erosion = cv2.erode(
                otsu_mask, kernel, iterations=1
            )
            dilation = cv2.dilate(
                otsu_mask, kernel, iterations=1
            )
            opening = cv2.morphologyEx(
                otsu_mask, cv2.MORPH_OPEN, kernel
            )
            closing = cv2.morphologyEx(
                otsu_mask, cv2.MORPH_CLOSE, kernel
            )

            cols = st.columns(4)

            for col, (name, result) in zip(
                cols,
                [
                    ("Erosion", erosion),
                    ("Dilation", dilation),
                    ("Opening", opening),
                    ("Closing", closing)
                ]
            ):
                col.image(result, caption=name)

            st.caption(
                "Classical thresholding is an intensity-based baseline. "
                "These masks are not ground-truth lesion annotations."
            )

        # =============================================
        # U-NET PREDICTION
        # =============================================

        elif page in [
            "Feature Extraction",
            "U-Net Segmentation",
            "Random Forest Classification"
        ]:

            if not models_loaded:
                st.error("Models could not be loaded.")
                st.stop()

            probability, predicted_mask = (
                get_unet_prediction(rgb)
            )

            overlay = make_overlay(
                rgb, predicted_mask
            )

            if page == "U-Net Segmentation":

                st.subheader("U-Net Segmentation Results")

                c1, c2 = st.columns(2)

                c1.image(rgb, caption="Original Image")
                c2.image(
                    predicted_mask * 255,
                    caption="Predicted Binary Mask"
                )

                st.image(
                    overlay,
                    caption="Lesion Overlay"
                )

                lesion_percentage = (
                    np.mean(predicted_mask) * 100
                )

                st.metric(
                    "Predicted Lesion Area",
                    f"{lesion_percentage:.2f}%"
                )

                st.download_button(
                    "Download Predicted Mask",
                    data=Image.fromarray(
                        predicted_mask * 255
                    ).tobytes(),
                    file_name="predicted_mask.raw",
                    mime="application/octet-stream"
                )

                mask_png = Image.fromarray(
                    predicted_mask * 255
                )

                import io
                buffer = io.BytesIO()
                mask_png.save(buffer, format="PNG")

                st.download_button(
                    "Download Mask as PNG",
                    data=buffer.getvalue(),
                    file_name="predicted_lesion_mask.png",
                    mime="image/png"
                )

                st.warning(
                    "Experimental segmentation only. "
                    "Not a clinically validated medical result."
                )

            # =========================================
            # FEATURE EXTRACTION
            # =========================================

            elif page == "Feature Extraction":

                st.subheader("Extracted 24 Features")

                feature_df = extract_features(
                    rgb, predicted_mask
                )

                st.dataframe(
                    feature_df.T.rename(
                        columns={0: "Value"}
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Download Feature CSV",
                    data=feature_df.to_csv(index=False),
                    file_name="skin_lesion_features.csv",
                    mime="text/csv"
                )

                st.info(
                    "Shape, colour and texture features are calculated "
                    "using the U-Net predicted lesion mask."
                )

            # =========================================
            # RANDOM FOREST CLASSIFICATION
            # =========================================

            elif page == "Random Forest Classification":

                st.subheader("Random Forest Prediction")

                feature_df = extract_features(
                    rgb, predicted_mask
                )

                prediction = rf_model.predict(
                    feature_df
                )[0]

                probabilities = rf_model.predict_proba(
                    feature_df
                )[0]

                classes = list(rf_model.classes_)

                probability_map = {
                    int(label): float(prob)
                    for label, prob in zip(
                        classes, probabilities
                    )
                }

                melanoma_probability = (
                    probability_map.get(1, 0)
                )

                non_melanoma_probability = (
                    probability_map.get(0, 0)
                )

                st.subheader("Prediction Result")

                if int(prediction) == 1:
                    st.error(
                        "Model output: Melanoma class"
                    )
                else:
                    st.success(
                        "Model output: Non-Melanoma class"
                    )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Melanoma Class Score",
                    f"{melanoma_probability * 100:.2f}%"
                )

                c2.metric(
                    "Non-Melanoma Class Score",
                    f"{non_melanoma_probability * 100:.2f}%"
                )

                st.subheader("Extracted Features")
                st.dataframe(
                    feature_df.T.rename(
                        columns={0: "Value"}
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Download Prediction Features",
                    data=feature_df.to_csv(index=False),
                    file_name="prediction_features.csv",
                    mime="text/csv"
                )

                st.warning(
                    "This is an experimental machine-learning "
                    "class output, not a diagnosis. The model was "
                    "trained using ground-truth masks, while this "
                    "prediction uses a U-Net estimated mask. "
                    "Its probabilities are not clinical risk estimates."
                )


# =====================================================
# 11. MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.header("Model Evaluation and Comparison")

    st.subheader("U-Net Test Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("IoU", "48.87%")
    c2.metric("Dice", "58.61%")
    c3.metric("Pixel Accuracy", "97.84%")

    st.subheader("Classical Segmentation")

    classical_df = pd.DataFrame({
        "Technique": [
            "Binary Threshold",
            "Otsu Threshold",
            "Adaptive Threshold"
        ],
        "IoU": [0.0303, 0.0262, 0.0694]
    })

    st.dataframe(
        classical_df,
        use_container_width=True
    )

    st.subheader("Segmentation Comparison")

    fig, ax = plt.subplots()

    ax.bar(
        ["Adaptive Threshold", "U-Net"],
        [0.0694, 0.4887]
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU")
    ax.set_title("Segmentation IoU Comparison")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Random Forest Classification")

    rf_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Score": [
            0.7619,
            0.7333,
            0.9167,
            0.8148,
            0.8519
        ]
    })

    st.dataframe(
        rf_df,
        use_container_width=True
    )

    fig, ax = plt.subplots()

    ax.bar(
        rf_df["Metric"],
        rf_df["Score"]
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Random Forest Performance")

    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Segmentation metrics and classification metrics measure "
        "different tasks and should not be directly ranked together."
    )


# =====================================================
# 12. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("About the Project")

    st.write("""
    **Project Title**

    AI-Based Intelligent Skin Lesion Image Processing,
    Segmentation and Classification System.

    **Dataset**
    - 206 original skin lesion images
    - 119 melanoma images
    - 87 non-melanoma images
    - 206 corresponding contour masks

    **Technologies**
    - Python
    - OpenCV
    - NumPy
    - Pandas
    - Matplotlib
    - TensorFlow / Keras
    - Scikit-learn
    - Streamlit

    **Models**
    - Random Forest Classification
    - U-Net Segmentation

    **Implemented Image Processing**
    - Image enhancement
    - Frequency analysis
    - Thresholding
    - Edge detection
    - Morphological operations
    - Shape, colour and texture feature extraction
    """)

    st.subheader("Limitations")

    st.write("""
    - The dataset contains a limited number of images.
    - The class distribution is imbalanced.
    - Segmentation performance requires improvement.
    - The models have not been clinically validated.
    """)

    st.subheader("Future Scope")

    st.write("""
    - Increase dataset size.
    - Improve segmentation architectures.
    - Evaluate on independent datasets.
    - Improve model generalization.
    - Develop a clinically validated workflow through appropriate research.
    """)

    st.warning(
        "This academic prototype is not a medical diagnostic tool "
        "and must not be used to make medical decisions."
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "Skin Lesion AI Dashboard | Academic Digital Image Processing Project"
)
