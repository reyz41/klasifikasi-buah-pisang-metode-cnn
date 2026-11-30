import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Buah Pisang Berbasis CNN", page_icon="🍎", layout="centered"
)
st.title("Klasifikasi Buah Berbasis CNN")
st.write(
    "Unggah gambar buah pisang untuk memprediksi kelasnya menggunakan model yang sudah dilatih."
)

# 1. Sesuaikan dengan nama file model tersimpan & ukuran input saat training
MODEL_PATH = "model_klasifikasi_pisang.keras"
IMG_SIZE = (200, 200)  # ubah sesuai ukuran (tinggi, lebar) saat training
CLASS_NAMES = [
    "Unripe",
    "Ripe",
    "Overripe",
    "Rotten",
] 


@st.cache_resource
def load_trained_model(path: str):
  # Memuat model sekali saja dan menyimpannya di cache agar tidak berulang
  return tf.keras.models.load_model(path)


def preprocess_image(image: Image.Image, target_size: tuple[int, int]):
  image = image.convert("RGB").resize(target_size)
  img_array = np.array(image, dtype=np.float32)
  # Jika saat training memakai rescale=1./255, aktifkan baris di bawah ini:
  img_array = img_array / 255.0
  # Tambahkan dimensi batch: (1, tinggi, lebar, 3)
  return np.expand_dims(img_array, axis=0)


# Muat model (tanpa training/epoch)
try:
  model = load_trained_model(MODEL_PATH)
except Exception as e:
  st.error(
      f"Gagal memuat file model '{MODEL_PATH}'. Pastikan file model sudah"
      f" di-upload ke repository GitHub.\nDetail: {e}"
  )
  st.stop()

# 2. Input gambar dari pengguna
uploaded_file = st.file_uploader(
    "Pilih gambar buah pisang", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
  image = Image.open(uploaded_file)
  st.image(image, caption="Gambar yang diunggah", use_container_width=True)

  if st.button("Prediksi Buah Pisang", type="primary"):
    with st.spinner("Sedang memproses prediksi..."):
      input_tensor = preprocess_image(image, IMG_SIZE)
      preds = model.predict(input_tensor, verbose=0)

      # Tangani output softmax (multi-kelas) maupun sigmoid (2 kelas)
      probs = preds[0]
      num_classes = max(len(CLASS_NAMES), len(probs))
      labels = [
      CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
      for i in range(num_classes)
      ]
      scores = [
      float(np.clip(probs[i], 0.0, 1.0)) if i < len(probs) else 0.0
      for i in range(num_classes)
      ]

      best_idx = int(np.argmax(scores))
      best_label = labels[best_idx]
      best_pct = scores[best_idx] * 100.0

      st.success(f"**Hasil Prediksi:** {best_label} (**{best_pct:.2f}%**)")

# Tampilkan seluruh kelas beserta persentasenya tanpa nomor urutan
st.subheader("Probabilitas Tiap Kelas")
for label, score in zip(labels, scores):
  pct = score * 100.0
  st.write(f"- **{label}:** {pct:.2f}%")
  st.progress(score)
