import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import tensorflow as tf

# ==========================================
# KONFIGURASI HALAMAN & MODEL
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Kematangan Buah Pisang Berbasis CNN",
    page_icon="🍌",
    layout="centered",
)

st.title("Klasifikasi Kematangan Buah Pisang Berbasis CNN")
st.write(
    "Drag-and-drop atau pilih gambar buah pada area unggah di bawah untuk"
    " melihat hasil prediksi kelas dan tingkat probabilitasnya."
)

MODEL_PATH = "model_klasifikasi_pisang.keras" 
IMG_SIZE = (200, 200)
CLASS_NAMES = [
    "unripe",
    "ripe",
    "overripe",
    "rotten",
]  


@st.cache_resource(show_spinner="Memuat model CNN...")
def load_cnn_model(path: str):
  try:
    return tf.keras.models.load_model(path), None
  except Exception as exc:
    return None, f"Gagal memuat model '{path}': {exc}"


def preprocess_image(image: Image.Image, target_size: tuple[int, int]):
  img_rgb = image.convert("RGB")
  img_resized = img_rgb.resize(target_size, Image.Resampling.BILINEAR)
  arr = np.asarray(img_resized, dtype=np.float32) / 255.0
  return np.expand_dims(arr, axis=0)


# ==========================================
# MUAT MODEL
# ==========================================
model, model_err = load_cnn_model(MODEL_PATH)
if model_err is not None or model is None:
  st.error(model_err or "Model gagal dimuat.")
  st.stop()

# ==========================================
# ANTARMUKA DRAG-AND-DROP CITRA
# ==========================================
uploaded_file = st.file_uploader(
    "Drag-and-drop gambar buah pisang ke sini atau klik untuk memilih file",
    type=["jpg", "jpeg", "png", "webp"],
    help="Format yang didukung: JPG, JPEG, PNG, WEBP",
)

if uploaded_file is not None:
  try:
    pil_img = Image.open(uploaded_file)
    pil_img.verify()
    image = Image.open(uploaded_file)
  except UnidentifiedImageError:
    st.error("File yang diunggah bukan gambar yang valid.")
    st.stop()
  except Exception as exc:
    st.error(f"Gagal membaca gambar: {exc}")
    st.stop()

  st.image(
      image,
      caption=f"Gambar yang diunggah: {uploaded_file.name}",
      use_container_width=True,
  )

  if st.button("Prediksi Buah", type="primary", use_container_width=True):
    try:
      with st.spinner("Sedang memproses prediksi..."):
        input_tensor = preprocess_image(image, IMG_SIZE)
        raw_preds = model.predict(input_tensor, verbose=0)

      probs = np.asarray(raw_preds[0], dtype=np.float32)
      if len(CLASS_NAMES) == 2 and probs.ndim == 1 and probs.size == 1:
        p_pos = float(np.clip(probs[0], 0.0, 1.0))
        probs = np.array([1.0 - p_pos, p_pos], dtype=np.float32)

      num_classes = max(len(CLASS_NAMES), probs.size)
      labels = [
          CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
          for i in range(num_classes)
      ]
      scores = [
          float(np.clip(probs[i], 0.0, 1.0)) if i < probs.size else 0.0
          for i in range(num_classes)
      ]

      best_idx = int(np.argmax(scores))
      best_label = labels[best_idx]
      best_pct = scores[best_idx] * 100.0

      st.success(f"**Hasil Prediksi:** {best_label} (**{best_pct:.2f}%**)")

      st.subheader("Probabilitas Tiap Kelas")
      for label, score in zip(labels, scores):
          pct = score * 100.0
          st.write(f"- **{label}:** {pct:.2f}%")
          st.progress(score)

    except ValueError as exc:
      st.error(f"Ketidaksesuaian dimensi input/model: {exc}")
    except Exception as exc:
      st.error(f"Terjadi kesalahan saat prediksi: {exc}")
