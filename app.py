
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

from mri_model import (
    build_model,
    load_gray,
    make_input,
    normalize,
    gradcam,
    CLASSES
)
import streamlit as st

st.logo("assets/pink_ribbon.png")


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Breast MRI Classification",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR = Path("models")
ASSETS_DIR = Path("assets")

MODEL_PATHS = [
    MODEL_DIR / f"resnet18_attention_mil_fold{i}.pt"
    for i in range(5)
]

RIBBON_PATH = ASSETS_DIR / "pink_ribbon.png"


# =====================================================
# 2. PINK OCTOBER THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #FFF7FA;
}

[data-testid="stHeader"] {
    background-color: #FFF7FA;
}

[data-testid="stSidebar"] {
    background-color: #FCE4EF;
}

.main-title {
    color: #D94F91;
    font-size: 40px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #80516A;
    text-align: center;
    font-size: 17px;
    margin-bottom: 25px;
}

.section-title {
    color: #C94F87;
    font-size: 24px;
    font-weight: 700;
    margin-top: 15px;
}

.result-box {
    background-color: #FCE4EF;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #F4B6D0;
}

.result-label {
    color: #80516A;
    font-size: 18px;
}

.result-value {
    color: #C94F87;
    font-size: 45px;
    font-weight: 800;
}

.info-box {
    background-color: #FFF0F5;
    border-left: 5px solid #E85D9E;
    padding: 15px;
    border-radius: 8px;
    color: #70445A;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #B36A8D;
    margin-top: 30px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD THE FIVE TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    models = []

    for path in MODEL_PATHS:

        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

        model = build_model(
            "resnet18_attention_mil",
            pretrained=False
        )

        state = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state)

        model.to(DEVICE)
        model.eval()

        models.append(model)

    return models


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def prepare_bag(pre_files, early_files, late_files):

    if not (
        len(pre_files) == len(early_files)
        == len(late_files)
    ):
        raise ValueError(
            "The three phases must contain the same number of slices."
        )

    slices = []

    for pre_file, early_file, late_file in zip(
        pre_files,
        early_files,
        late_files
    ):

        # Load and preprocess each MRI phase
        pre = load_gray(Image.open(pre_file))
        early = load_gray(Image.open(early_file))
        late = load_gray(Image.open(late_file))

        # Create the three input channels
        x = make_input(
            pre,
            early,
            late
        )

        slices.append(x)

    # Shape: (number of slices, 3, 224, 224)
    x = np.stack(slices)

    bag = torch.from_numpy(x).float().to(DEVICE)

    # Apply the same normalization as training
    bag = normalize(bag)

    return bag


# =====================================================
# 5. ENSEMBLE PREDICTION
# =====================================================

def predict_breast(models, bag):

    predictions = []

    with torch.no_grad():

        for model in models:

            probabilities = model.breast_probs(bag)

            predictions.append(
                probabilities.cpu().numpy()
            )

    # Average predictions from the five fold models
    mean_probabilities = np.mean(
        predictions,
        axis=0
    )

    predicted_id = int(
        np.argmax(mean_probabilities)
    )

    return predicted_id, mean_probabilities


# =====================================================
# 6. GRAD-CAM VISUALIZATION
# =====================================================

def show_gradcam(model, bag, class_id):

    # Get the most influential slice and its heatmap
    best_slice, heatmap = gradcam(
        model,
        bag,
        class_id
    )

    # Get the corresponding W0 image
    original = bag[
        best_slice, 0
    ].detach().cpu().numpy()

    # Reverse normalization for display
    original = np.clip(
        original * 0.25 + 0.5,
        0,
        1
    )

    fig, ax = plt.subplots(
        figsize=(5, 5)
    )

    ax.imshow(
        original,
        cmap="gray"
    )

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.4
    )

    ax.set_title(
        f"Grad-CAM - Slice {best_slice + 1}",
        fontsize=13
    )

    ax.axis("off")

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


# =====================================================
# 7. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    'Breast MRI Classification'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-assisted breast MRI analysis using deep learning'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="info-box">
<strong>About this project</strong><br>
An academic project exploring breast MRI classification
using ResNet18 and Multiple Instance Learning (MIL).
</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. SIDEBAR
# =====================================================

with st.sidebar:

    if RIBBON_PATH.exists():

        st.image(
            str(RIBBON_PATH),
            width=110
        )

    st.markdown(
        "<h2 style='color:#C94F87;'>Pink October</h2>",
        unsafe_allow_html=True
    )

    st.write(
        "Breast cancer awareness and the importance "
        "of early detection."
    )

    st.divider()

    st.markdown("### Model information")

    st.write("**Architecture:** ResNet18 Attention MIL")
    st.write("**Models:** 5 fold models")
    st.write("**Input phases:** W0, W2, W7")
    st.write("**Classes:** ACR2, ACR3, ACR4, ACR5")

    st.divider()

    st.caption(
        "Academic research prototype"
    )


# =====================================================
# 9. MRI IMAGE UPLOAD
# =====================================================

st.markdown(
    '<div class="section-title">'
    'Upload MRI Images'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload corresponding MRI slices from the same breast "
    "for each of the three phases."
)

st.markdown("""
<div class="info-box">
<strong>Important:</strong> Upload the slices in the same
anatomical order for W0, W2 and W7. The first W0 slice
must correspond to the first W2 and W7 slices, and so on.
</div>
""", unsafe_allow_html=True)


col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("### W0")
    st.caption("Pre-contrast phase")

    pre_files = st.file_uploader(
        "Upload W0 slices",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="w0"
    )

with col2:

    st.markdown("### W2")
    st.caption("Early post-contrast phase")

    early_files = st.file_uploader(
        "Upload W2 slices",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="w2"
    )

with col3:

    st.markdown("### W7")
    st.caption("Late post-contrast phase")

    late_files = st.file_uploader(
        "Upload W7 slices",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="w7"
    )


# =====================================================
# 10. IMAGE PREVIEW
# =====================================================

if pre_files and early_files and late_files:

    st.divider()

    st.markdown(
        '<div class="section-title">'
        'MRI Preview'
        '</div>',
        unsafe_allow_html=True
    )

    preview_cols = st.columns(3)

    phase_files = [
        pre_files,
        early_files,
        late_files
    ]

    phase_names = [
        "W0 - Pre-contrast",
        "W2 - Early phase",
        "W7 - Late phase"
    ]

    for col, files, name in zip(
        preview_cols,
        phase_files,
        phase_names
    ):

        with col:

            st.markdown(f"**{name}**")

            st.image(
                Image.open(files[0]),
                caption="First uploaded slice",
                use_container_width=True
            )

    if not (
        len(pre_files) == len(early_files)
        == len(late_files)
    ):

        st.warning(
            "The number of images must be equal in all three phases."
        )

    else:

        st.success(
            f"{len(pre_files)} corresponding slices uploaded."
        )


# =====================================================
# 11. ANALYZE MRI
# =====================================================

st.divider()

analyze = st.button(
    "Analyze MRI",
    type="primary",
    use_container_width=True
)


if analyze:

    if not pre_files or not early_files or not late_files:

        st.error(
            "Please upload images for all three MRI phases."
        )

    elif not (
        len(pre_files) == len(early_files)
        == len(late_files)
    ):

        st.error(
            "Please upload the same number of slices for each phase."
        )

    else:

        try:

            with st.spinner(
                "Loading models and analyzing MRI images..."
            ):

                # Load all five fold models
                models = load_models()

                # Prepare MRI input
                bag = prepare_bag(
                    pre_files,
                    early_files,
                    late_files
                )

                # Get ensemble prediction
                predicted_id, probabilities = predict_breast(
                    models,
                    bag
                )

                predicted_class = CLASSES[predicted_id]

            # =========================================
            # CLASSIFICATION RESULT
            # =========================================

            st.divider()

            st.markdown(
                '<div class="section-title">'
                'Classification Results'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">
                        Predicted ACR Category
                    </div>
                    <div class="result-value">
                        {predicted_class}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            # =========================================
            # CLASS PROBABILITIES
            # =========================================

            st.markdown("### Class probabilities")

            for i, label in enumerate(CLASSES):

                probability = float(probabilities[i])

                col_label, col_value = st.columns(
                    [3, 1]
                )

                with col_label:

                    st.write(f"**{label}**")

                with col_value:

                    st.write(
                        f"{probability * 100:.2f}%"
                    )

                st.progress(
                    probability
                )

            # =========================================
            # GRAD-CAM
            # =========================================

            st.divider()

            st.markdown(
                '<div class="section-title">'
                'Model Visualization'
                '</div>',
                unsafe_allow_html=True
            )

            st.write(
                "The heatmap highlights image regions that "
                "influenced the model's prediction."
            )

            # Use fold 0 as a representative model
            st.markdown(
                "**Grad-CAM visualization (Fold 0)**"
            )

            show_gradcam(
                models[0],
                bag,
                predicted_id
            )

            st.caption(
                "Grad-CAM shows model sensitivity. "
                "It is not a validated lesion localization method."
            )

        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="info-box">
<strong>Medical disclaimer:</strong><br>
This application is an academic research prototype.
Its predictions are not medical diagnoses and must not
be used to make clinical decisions.
</div>
""", unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        🎀 Breast MRI Classification 
    </div>
    """,
    unsafe_allow_html=True
)
