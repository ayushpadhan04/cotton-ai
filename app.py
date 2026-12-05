"""Cotton Leaf Doctor - Streamlit interface.   Run:  streamlit run app.py"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from knowledge import get_advice, DISCLAIMER
from predict import CottonPipeline

st.set_page_config(page_title="Cotton Leaf Doctor", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.badge {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: .6rem;}
.badge h2 {margin: 0; font-size: 1.7rem;}
.badge p {margin: .3rem 0 0 0; opacity: .85;}
.ok  {background:#e6f4ea; color:#14532d; border:1px solid #b7e1c1;}
.bad {background:#fdecea; color:#7f1d1d; border:1px solid #f5c2c0;}
.steps span {display:inline-block; background:#f0f2f6; border-radius:20px; padding:.25rem .8rem;
             margin:0 .25rem .4rem 0; font-size:.85rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading AI models...")
def get_pipeline():
    return CottonPipeline()


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


pipe = get_pipeline()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    use_cnn = st.toggle("CNN model (Xception)", value=pipe.cnn is not None, disabled=pipe.cnn is None)
    use_ml = st.toggle("Colour + texture ML", value=pipe.ml is not None, disabled=pipe.ml is None)
    w = st.slider("CNN weight in final decision", 0.0, 1.0, 0.6, 0.05,
                  disabled=not (use_cnn and use_ml))
    st.divider()
    st.markdown("**Photo tips**\n- One leaf, filling most of the frame\n- Daylight, no strong shadow\n"
                "- Keep the leaf in focus\n- Plain soil/ground background is fine")
    if pipe.cnn_error:
        st.warning(f"CNN not loaded: {pipe.cnn_error}")

# ------------------------------------------------------------------ header
st.title("🌿 Cotton Leaf Doctor")
st.caption("Upload a photo of a cotton leaf. The AI finds the diseased area, identifies the condition "
           "and suggests what to do.")
st.markdown('<div class="steps"><span>1 Input</span><span>2 Pre-processing</span><span>3 Segmentation</span>'
            '<span>4 Feature extraction</span><span>5 Classification</span><span>6 Result + advice</span></div>',
            unsafe_allow_html=True)

if not pipe.ready:
    st.info("No trained model found yet, so only segmentation and severity are shown. "
            "Train with `python train_ml.py` and `python train_cnn.py`.")

tab_up, tab_cam = st.tabs(["📁 Upload photo", "📷 Use camera"])
with tab_up:
    f_up = st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png", "webp"],
                            label_visibility="collapsed")
with tab_cam:
    f_cam = st.camera_input("Take a photo", label_visibility="collapsed")
src = f_up or f_cam

if src is None:
    st.stop()

pil = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

with st.spinner("Analysing leaf..."):
    res = pipe.analyze(bgr, use_cnn=use_cnn, use_ml=use_ml, cnn_weight=w)
seg = res["seg"]

# ------------------------------------------------------------------ result header
left, right = st.columns([1, 1.5], gap="large")
with left:
    st.image(pil, caption="Your photo", use_container_width=True)

with right:
    advice = None
    if res["label"]:
        advice = get_advice(res["label"])
        cls = "bad" if advice["status"] == "diseased" else "ok"
        icon = "⚠️" if advice["status"] == "diseased" else "✅"
        st.markdown(f'<div class="badge {cls}"><h2>{icon} {advice["title"]}</h2>'
                    f'<p>AI class: <b>{res["label"].title()}</b></p></div>', unsafe_allow_html=True)
        st.progress(res["confidence"], text=f'Confidence: {res["confidence"] * 100:.1f}%')
    else:
        st.warning("No classifier available - showing segmentation only.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Diseased area", f'{seg["severity"]:.1f}%', help="Share of the leaf covered by lesions")
    c2.metric("Lesion spots", seg["n_lesions"])
    c3.metric("Leaf in photo", f'{seg["leaf_area_ratio"] * 100:.0f}%')

    if res["no_leaf"]:
        st.warning("Very little green leaf was found. Retake the photo closer, in daylight.")
    elif res["confidence"] is not None and res["confidence"] < 0.60:
        st.warning("The AI is not very sure. Retake the photo (sharp, well lit, one leaf) or ask an expert.")
    if advice and advice["status"] == "healthy" and seg["severity"] > 15:
        st.info("The classifier says healthy, but a large non-green area was detected. "
                "Check the 'How the AI saw it' tab - it may be soil, a shadow or dry tissue.")

# ------------------------------------------------------------------ tabs
t1, t2, t3 = st.tabs(["🩺 Diagnosis & solution", "🔬 How the AI saw it", "📄 Report"])

with t1:
    if advice:
        st.subheader("What this means")
        st.write(advice["summary"])
        st.subheader("What to do now")
        for s in advice["immediate"]:
            st.markdown(f"- {s}")
        if advice["treatment"]:
            st.subheader("Treatment options")
            for s in advice["treatment"]:
                st.markdown(f"- {s}")
        st.subheader("Prevention")
        for s in advice["prevention"]:
            st.markdown(f"- {s}")
        st.caption(DISCLAIMER)
    else:
        st.write("Train a model to see recommendations.")

with t2:
    st.markdown("**Pipeline stages**")
    cols = st.columns(5)
    stages = [("1 Input", rgb(cv2.resize(bgr, (256, 256)))), ("2 Pre-processed", rgb(seg["image"])),
              ("3a Leaf mask", seg["leaf_mask"]), ("3b Disease regions", seg["lesion_mask"]),
              ("3c Overlay (red = disease)", rgb(seg["overlay"]))]
    for col, (name, im) in zip(cols, stages):
        col.image(im, caption=name, use_container_width=True)

    if res["probs"]:
        st.markdown("**Class probabilities**")
        df = pd.DataFrame({k: v for k, v in res["probs"].items()}, index=[c.title() for c in pipe.classes])
        if res["probs_final"] is not None and len(res["probs"]) > 1:
            df["Final decision"] = res["probs_final"]
        st.bar_chart(df)

    st.markdown("**Extracted features**")
    feats = pd.Series(res["features"])
    g1, g2, g3 = st.columns(3)
    for col, prefix, title in ((g1, "color_", "Colour"), (g2, "texture_", "Texture"), (g3, "lesion_", "Lesion / shape")):
        sub = feats[[k for k in feats.index if k.startswith(prefix)]]
        col.caption(title)
        col.dataframe(sub.rename(lambda k: k.replace(prefix, "")).round(3).to_frame("value"),
                      height=260, use_container_width=True)

with t3:
    lines = ["COTTON LEAF ANALYSIS REPORT", "=" * 30]
    if res["label"]:
        lines += [f"Result: {advice['title']}", f"AI class: {res['label']}",
                  f"Confidence: {res['confidence'] * 100:.1f}%"]
    lines += [f"Diseased area: {seg['severity']:.1f}% of leaf", f"Lesion spots: {seg['n_lesions']}", ""]
    if advice:
        for head, key in (("What to do now", "immediate"), ("Treatment", "treatment"), ("Prevention", "prevention")):
            if advice[key]:
                lines += [head + ":"] + [f"  - {s}" for s in advice[key]] + [""]
    lines.append(DISCLAIMER)
    report = "\n".join(lines)
    st.text(report)
    st.download_button("⬇️ Download report", report, file_name="cotton_leaf_report.txt")
