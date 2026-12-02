# ResNet-18 Image Classifier (CPU) — BSD3513 Lab Report 5

A simple CPU-only computer vision web app built with **PyTorch** and **Streamlit**.
Upload JPG/PNG images and a ResNet-18 network pre-trained on ImageNet (1,000 classes)
returns the **top-5 predicted classes** with probabilities, as a table and a bar chart.

- **Live app:** https://bsd3513-lab5-image-classifier.streamlit.app
- **Course:** BSD3513 Introduction to Artificial Intelligence, Chapter 5: Computer Vision

![App screenshot](screenshots/app.jpg)

## Features

- Pre-trained ResNet-18 (`ResNet18_Weights.DEFAULT`, ImageNet-1K) in evaluation mode
- Official preprocessing from the weights (resize 256 → centre-crop 224 → normalise)
- CPU-only inference with `torch.no_grad()`
- Softmax probabilities, top-5 table (Pandas) and bar chart
- Multiple image upload, confidence level and inference time per image
- Sidebar explaining the model, device, pipeline and limitations

## Process path

```
Upload JPG/PNG → PIL RGB image → Resize 256 → CenterCrop 224 → ToTensor [0,1]
→ Normalise (ImageNet mean/std) → tensor (1, 3, 224, 224)
→ ResNet-18 forward pass (CPU, no_grad) → 1,000 logits → softmax
→ top-5 classes → table + bar chart
```

## Run locally

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the ResNet-18 weights (~45 MB) into the PyTorch cache.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. Go to <https://share.streamlit.io>, click **Create app**, and pick the repository.
3. Set **Main file path** to `app.py` and, under *Advanced settings*, choose Python 3.12.
4. Click **Deploy**. `requirements.txt` installs the CPU-only PyTorch wheels.

## Project structure

```
├── app.py                 # Streamlit app (Steps 1–9 of the lab)
├── requirements.txt       # Dependencies (CPU-only PyTorch)
├── .streamlit/config.toml # Upload size and theme
├── screenshots/           # Screenshots used in this README and the report
├── test_images/           # Six sample images used for testing (Step 10)
└── README.md
```

## Limitations

- Recognises only the 1,000 ImageNet classes (there is no "person" class).
- Image classification gives one label for the whole image; it does not locate objects.
- Softmax probabilities show relative preference, not calibrated certainty.
