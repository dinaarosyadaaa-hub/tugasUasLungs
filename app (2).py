import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Medical Image Enhancement Dashboard",
    page_icon="🩺",
    layout="wide"
)

# ==================== SIDEBAR ====================
st.sidebar.title("🩺 Medical Image Dashboard")
menu = st.sidebar.radio("Pilih Menu", ["Image Enhancement", "About Me"])

# ==================== HALAMAN ABOUT ME ====================
if menu == "About Me":
    st.title("👋 About Me")
    st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 👤 Profil Mahasiswa")
        st.info("""
        **Nama**  
        Dina Rosyada Aulia

        **NPM**  
        24111500014

        **Prodi**  
        Teknik Biomedis

        **Mata Kuliah**  
        Modalitas Citra Medis
        """)

    with col2:
        st.markdown("### 📌 Deskripsi Proyek")
        st.success("""
        **Judul Proyek**  
        Pengembangan Dashboard Interaktif untuk Analisis Citra Medis

        **Topik**  
        Topik A — Image Enhancement & Denoising

        **Tujuan**  
        Membuat aplikasi berbasis web (Streamlit) yang memungkinkan pengguna 
        mengunggah citra medis, mengatur parameter pemrosesan secara interaktif, 
        dan melihat hasilnya secara real-time.
        """)

    st.markdown("---")
    st.markdown("### 🛠️ Fitur yang Tersedia")
    st.markdown("""
    1. **Pengaturan Brightness (Kecerahan)**
    2. **Pengaturan Contrast (Kontras)**
    3. **Histogram Equalization**
    4. **Filter Gaussian Blur** (dengan parameter Kernel Size & Sigma)
    5. **Filter Median** (dengan parameter Kernel Size)
    6. **Filter Bilateral** (dengan parameter Diameter, Sigma Color, Sigma Space)
    7. Tampilan perbandingan **Original Image** vs **Processed Image**
    8. Analisis **Histogram** (opsional)
    """)

    st.markdown("---")
    st.caption("© 2026 - UAS Modalitas Citra Medis")
    st.stop()

# ==================== HALAMAN UTAMA (IMAGE ENHANCEMENT) ====================
st.title("🩺 Image Enhancement & Denoising")
st.markdown("Upload citra medis, atur parameter secara interaktif, dan lihat hasilnya secara real-time.")
st.markdown("---")

# Upload gambar
uploaded_file = st.file_uploader(
    "📁 Upload Citra Medis (JPG / PNG / JPEG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Baca gambar
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    # Konversi ke format OpenCV (BGR)
    if len(img_array.shape) == 3:
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_array.copy()

    # ==================== PARAMETER DI SIDEBAR ====================
    st.sidebar.header("⚙️ Parameter Pemrosesan")

    # 1. Brightness & Contrast
    st.sidebar.subheader("1. Brightness & Contrast")
    brightness = st.sidebar.slider("Brightness", -100, 100, 0)
    contrast = st.sidebar.slider("Contrast", 0.5, 3.0, 1.0, 0.1)

    # 2. Histogram Equalization
    st.sidebar.subheader("2. Histogram Equalization")
    use_histeq = st.sidebar.checkbox("Aktifkan Histogram Equalization", value=False)

    # 3. Filter Denoising
    st.sidebar.subheader("3. Filter Denoising")
    filter_type = st.sidebar.selectbox(
        "Pilih Filter",
        ["None", "Gaussian Blur", "Median Filter", "Bilateral Filter"]
    )

    # Parameter filter dinamis
    if filter_type == "Gaussian Blur":
        ksize = st.sidebar.slider("Kernel Size (ganjil)", 1, 31, 5, 2)
        sigma = st.sidebar.slider("Sigma", 0.1, 10.0, 1.0, 0.1)
    elif filter_type == "Median Filter":
        ksize = st.sidebar.slider("Kernel Size (ganjil)", 1, 31, 5, 2)
    elif filter_type == "Bilateral Filter":
        d = st.sidebar.slider("Diameter", 1, 15, 9)
        sigma_color = st.sidebar.slider("Sigma Color", 1, 150, 75)
        sigma_space = st.sidebar.slider("Sigma Space", 1, 150, 75)

    # ==================== PROSES CITRA ====================
    processed = img_bgr.copy()

    # 1. Brightness & Contrast
    processed = cv2.convertScaleAbs(processed, alpha=contrast, beta=brightness)

    # 2. Histogram Equalization
    if use_histeq:
        if len(processed.shape) == 3:
            yuv = cv2.cvtColor(processed, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            processed = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            processed = cv2.equalizeHist(processed)

    # 3. Filter
    if filter_type == "Gaussian Blur":
        if ksize % 2 == 0:
            ksize += 1
        processed = cv2.GaussianBlur(processed, (ksize, ksize), sigma)
    elif filter_type == "Median Filter":
        if ksize % 2 == 0:
            ksize += 1
        processed = cv2.medianBlur(processed, ksize)
    elif filter_type == "Bilateral Filter":
        processed = cv2.bilateralFilter(processed, d, sigma_color, sigma_space)

    # ==================== TAMPILAN HASIL ====================
    st.subheader("🖼️ Hasil Pemrosesan")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Original Image**")
        st.image(img_array, use_container_width=True)

    with col2:
        st.markdown("**Processed Image**")
        if len(processed.shape) == 3:
            processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            st.image(processed_rgb, use_container_width=True)
        else:
            st.image(processed, use_container_width=True)

    # ==================== HISTOGRAM ====================
    st.markdown("---")
    st.subheader("📊 Analisis Histogram")
    show_hist = st.checkbox("Tampilkan Histogram", value=False)

    if show_hist:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram Original
        if len(img_array.shape) == 3:
            for i, color in enumerate(['r', 'g', 'b']):
                hist = cv2.calcHist([img_array], [i], None, [256], [0, 256])
                axes[0].plot(hist, color=color)
        else:
            hist = cv2.calcHist([img_array], [0], None, [256], [0, 256])
            axes[0].plot(hist, color='gray')
        axes[0].set_title("Histogram Original")
        axes[0].set_xlim([0, 256])
        axes[0].set_xlabel("Intensitas Pixel")
        axes[0].set_ylabel("Jumlah Pixel")

        # Histogram Processed
        if len(processed.shape) == 3:
            processed_show = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            for i, color in enumerate(['r', 'g', 'b']):
                hist = cv2.calcHist([processed_show], [i], None, [256], [0, 256])
                axes[1].plot(hist, color=color)
        else:
            hist = cv2.calcHist([processed], [0], None, [256], [0, 256])
            axes[1].plot(hist, color='gray')
        axes[1].set_title("Histogram Processed")
        axes[1].set_xlim([0, 256])
        axes[1].set_xlabel("Intensitas Pixel")
        axes[1].set_ylabel("Jumlah Pixel")

        plt.tight_layout()
        st.pyplot(fig)

else:
    st.info("👆 Silakan upload citra medis terlebih dahulu untuk memulai.")
    st.markdown("""
    **Tips:**
    - Gunakan citra X-Ray, CT Scan, atau MRI
    - Format yang didukung: JPG, PNG, JPEG
    - Setelah diupload, atur parameter di sidebar kiri
    """)
