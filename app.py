"""
BSD3513 Introduction to Artificial Intelligence - Lab Report 5
Computer Vision: CPU-based image classification with PyTorch + Streamlit.

Pipeline (process path):
    Upload image -> PIL RGB image -> ResNet-18 preprocessing (resize 256,
    centre-crop 224, scale to [0, 1], ImageNet normalisation) -> tensor
    (1, 3, 224, 224) -> ResNet-18 forward pass (no gradients) -> 1,000 logits
    -> softmax probabilities -> top-5 classes -> table + bar chart.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

# ---------------------------------------------------------------------------
# Step 2: Import the required libraries
# ---------------------------------------------------------------------------
import os
import time
from io import BytesIO

# Step 3 (part 1): hide any GPU *before* torch is imported, so the app is CPU-only.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models

# ---------------------------------------------------------------------------
# Step 1: Page title and layout (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResNet-18 Image Classifier (CPU) | BSD3513 Lab 5",
    page_icon="🖼️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Step 3 (part 2): Force CPU execution
# ---------------------------------------------------------------------------
DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))  # keep CPU use predictable

TOP_K = 5
ACCEPTED_TYPES = ["jpg", "jpeg", "png"]


# ---------------------------------------------------------------------------
# Step 4 + Step 5: Load pre-trained ResNet-18 and its recommended transforms
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading pre-trained ResNet-18 weights...")
def load_model():
    """Load ResNet-18 (ImageNet-1K weights) once, in evaluation mode, on CPU.

    Returns the model, the preprocessing transform bundled with the weights,
    and the list of 1,000 ImageNet class names.
    """
    weights = models.ResNet18_Weights.DEFAULT          # IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()                                       # Step 4: evaluation mode
    preprocess = weights.transforms()                  # Step 5: official transforms
    categories = weights.meta["categories"]
    return model, preprocess, categories


# ---------------------------------------------------------------------------
# Step 7 + Step 8: Image -> tensor -> inference -> softmax -> top-5
# ---------------------------------------------------------------------------
def classify(image: Image.Image, model, preprocess, categories, top_k: int = TOP_K):
    """Classify one PIL image and return (top-k DataFrame, details dict)."""
    # Step 7a: convert the image into a normalised tensor and add a batch dimension
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)   # shape (1, 3, 224, 224)

    # Step 7b: forward pass without gradient computation
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_tensor)[0]                        # shape (1000,)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Step 8: softmax turns raw scores (logits) into probabilities that sum to 1
    probabilities = torch.softmax(logits, dim=0)
    top_probs, top_ids = torch.topk(probabilities, top_k)

    results = pd.DataFrame(
        {
            "Rank": range(1, top_k + 1),
            "Class": [categories[i] for i in top_ids.tolist()],
            "Probability": top_probs.tolist(),
        }
    )
    details = {
        "tensor_shape": tuple(input_tensor.shape),
        "inference_ms": elapsed_ms,
        "top5_total": float(top_probs.sum()),
    }
    return results, details


def confidence_level(p: float) -> str:
    """Translate the top-1 probability into a plain-language confidence level."""
    if p >= 0.80:
        return "High"
    if p >= 0.50:
        return "Moderate"
    if p >= 0.20:
        return "Low"
    return "Very low (likely outside ImageNet or ambiguous)"


def read_image(uploaded_file):
    """Open an uploaded file as an RGB PIL image; return None if unreadable."""
    try:
        return Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None


def show_result(name: str, image: Image.Image, model, preprocess, categories):
    """Display one image with its top-5 table and bar chart (Steps 8-9)."""
    results, details = classify(image, model, preprocess, categories)
    top1 = results.iloc[0]

    col_img, col_out = st.columns([1, 2], gap="large")
    with col_img:
        st.image(image, caption=f"{name} ({image.width}×{image.height} px)", width="stretch")

    with col_out:
        st.markdown(f"#### Top-1 prediction: **{top1['Class']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Confidence", f"{top1['Probability']:.1%}")
        m2.metric("Confidence level", confidence_level(top1["Probability"]).split(" (")[0])
        m3.metric("CPU inference", f"{details['inference_ms']:.0f} ms")

        # Step 8: top-5 table
        table = results.copy()
        table["Probability"] = table["Probability"].map(lambda p: f"{p:.2%}")
        st.dataframe(table, hide_index=True, width="stretch")

        # Step 9: bar chart of the top-5 probabilities
        # sort="-Probability" keeps the bars in rank order (highest first).
        # With horizontal=True Streamlit swaps the axes: x_label is the class axis.
        st.bar_chart(results, x="Class", y="Probability", horizontal=True,
                     sort="-Probability", x_label="Class", y_label="Probability")

        st.caption(
            f"Input tensor shape: {details['tensor_shape']} · "
            f"Top-5 probabilities cover {details['top5_total']:.1%} of the total."
        )


# ---------------------------------------------------------------------------
# Step 6: User interface
# ---------------------------------------------------------------------------
def main():
    st.title("🖼️ Image Classifier with ResNet-18 (CPU)")
    st.write(
        "Upload one or more JPG/PNG images. A ResNet-18 network pre-trained on "
        "ImageNet (1,000 classes) predicts what each image shows and lists the "
        "top-5 classes with their probabilities."
    )

    with st.sidebar:
        st.header("About this app")
        st.markdown(
            f"- **Model:** ResNet-18 (ImageNet-1K weights, ~11.7 M parameters)\n"
            f"- **Device:** {DEVICE.type.upper()} only\n"
            f"- **Threads:** {torch.get_num_threads()}\n"
            f"- **PyTorch:** {torch.__version__}"
        )
        with st.expander("Process path (pipeline)"):
            st.markdown(
                "1. Upload image (JPG/PNG)\n"
                "2. Convert to RGB with PIL\n"
                "3. Resize to 256, centre-crop 224×224\n"
                "4. Scale pixels to [0, 1] and normalise with ImageNet mean/std\n"
                "5. Tensor (1, 3, 224, 224) → ResNet-18, `torch.no_grad()`\n"
                "6. 1,000 logits → softmax probabilities\n"
                "7. Top-5 classes → table and bar chart"
            )
        with st.expander("Limitations"):
            st.markdown(
                "- Only knows the 1,000 ImageNet classes (no 'person' class, for example).\n"
                "- Gives one label per image; it does not locate objects.\n"
                "- Probabilities are not calibrated certainty."
            )

    uploaded_files = st.file_uploader(
        "Choose image file(s)",
        type=ACCEPTED_TYPES,
        accept_multiple_files=True,
        help="You can upload several images to compare results.",
    )

    if not uploaded_files:
        st.info("👆 Upload a JPG or PNG image to start classification.")
        return

    model, preprocess, categories = load_model()

    for uploaded in uploaded_files:
        st.divider()
        st.subheader(uploaded.name)
        image = read_image(uploaded)
        if image is None:
            st.error("Could not read this file as an image. Please upload a valid JPG or PNG.")
            continue
        with st.spinner(f"Classifying {uploaded.name}..."):
            show_result(uploaded.name, image, model, preprocess, categories)


if __name__ == "__main__":
    main()
