import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import subprocess

# ---------------- CONFIG ----------------
CLASS_NAMES = ["Benign", "Malignant", "Metastatic"]
VAL_PATH = r"C:\Users\admin\Downloads\Desktop - Copy\EdgeAware_Liver_Lesion_final_year_Project\dataset\val"
OLLAMA_EXE = r"C:\Users\admin\AppData\Local\Programs\Ollama\ollama.exe"
OLLAMA_MODEL = "qwen2.5:0.5b"

st.set_page_config("Edge-Aware Liver Lesion Classification", "🩺", layout="wide")

# ---------------- SESSION STATE ----------------
if "pred_label" not in st.session_state:
    st.session_state.pred_label = None

# ---------------- STYLE ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f4f9ff 0%, #e8f6f2 100%);
    font-family: "Segoe UI", sans-serif;
}

/* Medical grid overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(31,111,139,0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(31,111,139,0.05) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

.glass {
    background: rgba(255,255,255,0.88);
    backdrop-filter: blur(6px);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.08);
}

.header-glow {
    background: linear-gradient(120deg, rgba(44,164,169,0.25), rgba(31,111,139,0.25));
    padding: 6px;
    border-radius: 22px;
    box-shadow: 0 0 40px rgba(44,164,169,0.35);
}

.section-card {
    background: rgba(255,255,255,0.92);
    border-left: 5px solid #2ca4a9;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.08);
}

.stButton > button {
    background: linear-gradient(90deg, #1f6f8b, #2ca4a9);
    color: white;
    border-radius: 10px;
    padding: 8px 20px;
    border: none;
    font-weight: 600;
}

img { border-radius: 12px; }

.footer {
    text-align:center;
    color:#6c8a9a;
    font-size:12px;
    padding:20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    model = models.efficientnet_b3(weights=None)
    model.classifier[1] = nn.Linear(1536, 3)
    state = torch.load("liver_classifier.pth", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

model = load_model()

# ---------------- PREPROCESSING ----------------
def stage1_hu(img):
    low, high = np.percentile(img, (5, 95))
    hu = np.clip(img, low, high)
    hu = cv2.normalize(hu, None, 0, 255, cv2.NORM_MINMAX)
    return hu.astype(np.uint8)

def stage2_clahe(img):
    return cv2.createCLAHE(3.0, (8, 8)).apply(img)

def stage3_edges(img):
    return cv2.dilate(cv2.Canny(img, 40, 120), np.ones((3,3), np.uint8), 1)

def stage4_multiscale(img):
    s2 = cv2.resize(img, None, fx=0.5, fy=0.5)
    s2 = cv2.resize(s2, img.shape[::-1])
    s3 = cv2.resize(img, None, fx=0.25, fy=0.25)
    s3 = cv2.resize(s3, img.shape[::-1])
    return cv2.addWeighted(img, 0.5, s2, 0.3, 0.2) + (s3 * 0.2).astype(np.uint8)

def stage5_guided(img, edges):
    return cv2.addWeighted(cv2.bilateralFilter(img, 11, 90, 90), 0.85, edges, 0.15, 0)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def to_tensor(img):
    return transform(Image.fromarray(img)).unsqueeze(0)

# ---------------- METRICS ----------------
@st.cache_resource
def compute_metrics():
    y_true, y_pred = [], []
    for i, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(VAL_PATH, cls)
        if not os.path.exists(folder):
            continue
        for f in os.listdir(folder):
            if f.lower().endswith((".png",".jpg",".jpeg")):
                img = np.array(Image.open(os.path.join(folder,f)).convert("L"))
                s1 = stage1_hu(img)
                s2 = stage2_clahe(s1)
                s3 = stage3_edges(s2)
                s4 = stage4_multiscale(s2)
                s5 = stage5_guided(s4, s3)
                with torch.no_grad():
                    pred = torch.argmax(model(to_tensor(s5)),1).item()
                y_true.append(i)
                y_pred.append(pred)

    if len(y_true) == 0:
        return 0, 0, 0, 0

    return (
        accuracy_score(y_true,y_pred),
        precision_score(y_true,y_pred,average="macro"),
        recall_score(y_true,y_pred,average="macro"),
        f1_score(y_true,y_pred,average="macro")
    )

ACC, PREC, REC, F1 = compute_metrics()

# ---------------- OLLAMA ----------------
def ollama_chat(question, label):
    prompt = f"""
You are a medical AI assistant inside a liver lesion diagnosis system.

Model prediction: {label}

User question: {question}

Answer clearly in simple academic language suitable for a final year project demo.
"""
    try:
        r = subprocess.run(
            [OLLAMA_EXE, "run", OLLAMA_MODEL, prompt],
            capture_output=True,
            text=True,
            timeout=90
        )
        if r.returncode != 0:
            return "Ollama failed to run. Ensure the model is downloaded."
        return r.stdout.strip() if r.stdout.strip() else "No response from AI."
    except Exception as e:
        return f"Ollama error: {e}"

# ---------------- HEADER ----------------
st.markdown("""
<div class="header-glow">
    <div class="glass" style="text-align:center;">
        <h1>🩺 Edge-Aware Liver Lesion Classification System</h1>
        <p>Five-Stage Image Enhancement • EfficientNet-B3 • Clinical AI Assistant</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------- INTRO ----------------
col1, col2 = st.columns([1.2, 2])

with col1:
    st.markdown("""
    <div class="section-card">
    <h4 style="color:#1f6f8b;">Clinical Capabilities</h4>
    <ul style="font-size:14px; line-height:1.7;">
        <li>CT Liver Image Interpretation</li>
        <li>Edge-Aware Enhancement</li>
        <li>Multi-Scale Feature Fusion</li>
        <li>Deep Learning Diagnosis</li>
        <li>AI Consultation</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="section-card" style="background:#eef7f3;">
    <b>Why This System?</b><br><br>
    Liver lesions often appear subtle in CT scans due to low contrast and noise.
    This system amplifies boundaries, texture, and scale-based features using a
    five-stage enhancement pipeline before deep learning classification—bringing
    clinical clarity to early diagnosis.
    </div>
    """, unsafe_allow_html=True)

st.divider()

uploaded = st.file_uploader("📤 Upload CT Image", ["png", "jpg", "jpeg"])

if not uploaded:
    st.info("Upload a CT image to begin analysis. The system will enhance the image and classify the lesion.")
else:
    img = np.array(Image.open(uploaded).convert("L"))
    s1 = stage1_hu(img)
    s2 = stage2_clahe(s1)
    s3 = stage3_edges(s2)
    s4 = stage4_multiscale(s2)
    s5 = stage5_guided(s4, s3)

    st.subheader("🔬 5-Stage Preprocessing Pipeline")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(img, caption="Original CT")
        st.image(s1, caption="Stage 1 – HU Windowing")
    with c2:
        st.image(s2, caption="Stage 2 – CLAHE")
        st.image(s3, caption="Stage 3 – Edge Map")
    with c3:
        st.image(s4, caption="Stage 4 – Multi-Scale")
        st.image(s5, caption="Stage 5 – Guided Output")

    st.divider()

    if st.button(" Run Classification"):
        with st.spinner("Analyzing lesion..."):
            with torch.no_grad():
                probs = torch.softmax(model(to_tensor(s5)), 1)[0].numpy()

        idx = int(np.argmax(probs))
        label = CLASS_NAMES[idx]
        conf = probs[idx] * 100
        st.session_state.pred_label = label

        st.success(f"Result: **{label}**  |  Confidence: **{conf:.2f}%**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{ACC*100:.2f}%")
        m2.metric("Precision", f"{PREC:.3f}")
        m3.metric("Recall", f"{REC:.3f}")
        m4.metric("F1-Score", f"{F1:.3f}")

# ---------------- CHAT ----------------
st.divider()
st.subheader("💬 AI Assistant")

if st.session_state.pred_label is None:
    st.info("Run classification to activate the AI assistant.")
else:
    q = st.text_input("Ask any medical or technical question")
    if st.button("Ask"):
        if q and q.strip():
            with st.spinner("Consulting medical AI..."):
                ans = ollama_chat(q, st.session_state.pred_label)
            st.markdown("### 🧠 AI Response")
            st.write(ans)

st.markdown("""
<div class="footer">
    Academic Medical AI System • Final Year Project • Edge-Aware Liver Diagnosis
</div>
""", unsafe_allow_html=True)
