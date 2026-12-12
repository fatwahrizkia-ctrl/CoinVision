"""Live-camera Streamlit application for experimental Indonesian coin counting."""

from pathlib import Path

import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer

from src.classification import (
    COIN_DENOMINATIONS,
    format_rupiah,
    validate_radius_references,
)
from src.coin_filter import CoinAppearanceClassifier
from src.detection import DetectionConfig
from src.live_camera import (
    DetectionImageSaver,
    LiveResultStore,
    create_video_frame_callback,
)


st.set_page_config(
    page_title="CoinVision | Kamera Live",
    page_icon="🪙",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    .coinvision-caption { color: #64748b; margin-top: -0.5rem; }
    div[data-testid="stMetric"] {
        background: #f1f5f9; border: 1px solid #e2e8f0;
        padding: 1rem; border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🪙 CoinVision")
st.markdown(
    '<p class="coinvision-caption">Kamera live untuk mendeteksi koin dari '
    "pola angkanya; diameter menjadi cadangan saat angka sulit dikenali.</p>",
    unsafe_allow_html=True,
)
st.warning(
    "Dataset berisi 4 foto sumber koin dengan 16 variasi turunan, 22 contoh "
    "benda non-koin, serta 2 crop hard-negative dari chip. Nominal utama "
    "dikenali dari pola visual area angka di tengah koin pada crop yang "
    "dinormalisasi ukurannya; jika tidak yakin, aplikasi memakai radius "
    "terkalibrasi sebagai cadangan. Ini bukan OCR umum dan hanya dilatih untuk "
    "empat nominal tersebut."
)

with st.sidebar:
    st.header("Parameter deteksi")
    st.caption(
        "Hough Circle Transform — param2 lebih rendah lebih sensitif, tetapi "
        "menghasilkan lebih banyak kandidat palsu."
    )

    dp = st.slider("dp — resolusi akumulator", 1.0, 3.0, 1.2, 0.1)
    min_distance = st.slider(
        "Jarak minimum antarpusat (piksel)", 10, 500, 60, 5
    )
    hough_threshold = st.slider(
        "param1 — ambang tepi internal Hough", 1, 300, 120
    )
    accumulator_threshold = st.slider(
        "param2 — ambang akumulator Hough", 1, 100, 18
    )
    min_radius = st.slider("Radius minimum (piksel)", 5, 200, 5, 1)
    max_radius = st.slider(
        "Radius maksimum (0 = otomatis)", 0, 500, 0, 1
    )
    blur_kernel = st.select_slider(
        "Ukuran kernel Gaussian Blur",
        options=[3, 5, 7, 9, 11, 13, 15],
        value=7,
    )
    canny_thresholds = st.slider(
        "Canny: rentang ambang",
        min_value=0,
        max_value=255,
        value=(50, 150),
    )
    canny_low, canny_high = canny_thresholds

    st.divider()
    st.header("Kalibrasi radius cadangan")
    st.caption(
        "Dipakai hanya jika pola angka koin sulit dikenali. Radius bergantung "
        "jarak kamera; nilai awal hanya contoh, bukan ukuran resmi."
    )
    default_radii = (28.0, 36.0, 44.0, 52.0)
    reference_radii = {}
    for denomination, default_radius in zip(
        COIN_DENOMINATIONS, default_radii
    ):
        reference_radii[denomination] = st.number_input(
            f"Radius acuan {format_rupiah(denomination)}",
            min_value=5.0,
            max_value=250.0,
            value=default_radius,
            step=1.0,
            key=f"radius_reference_{denomination}",
        )
    max_relative_error = st.slider(
        "Toleransi radius relatif (%)", 5, 60, 25, 5
    ) / 100.0

try:
    validate_radius_references(reference_radii)
except ValueError as error:
    st.error(f"Kalibrasi tidak valid: {error}")
    st.stop()

config = DetectionConfig(
    dp=dp,
    min_distance=min_distance,
    hough_param1=hough_threshold,
    hough_param2=accumulator_threshold,
    min_radius=min_radius,
    max_radius=max_radius,
    blur_kernel_size=blur_kernel,
    canny_threshold_low=canny_low,
    canny_threshold_high=canny_high,
)
settings_key = "_".join(
    str(value)
    for value in (
        dp,
        min_distance,
        hough_threshold,
        accumulator_threshold,
        min_radius,
        max_radius,
        blur_kernel,
        canny_low,
        canny_high,
        *reference_radii.values(),
        max_relative_error,
    )
)
store_key = "coinvision_live_result_store"
if store_key not in st.session_state:
    st.session_state[store_key] = LiveResultStore()
result_store = st.session_state[store_key]
project_root = Path(__file__).resolve().parent
classifier_key = "coinvision_coin_appearance_classifier"
if classifier_key not in st.session_state:
    st.session_state[classifier_key] = CoinAppearanceClassifier(
        project_root / "dataset"
    )
saver_key = "coinvision_detection_image_saver"
if saver_key not in st.session_state:
    st.session_state[saver_key] = DetectionImageSaver(project_root / "hasil")
video_callback = create_video_frame_callback(
    config,
    reference_radii,
    max_relative_error,
    result_store,
    st.session_state[classifier_key],
    st.session_state[saver_key],
)

st.subheader("Kamera live")
st.caption(
    "Tekan START dan izinkan akses kamera pada browser. Letakkan koin terpisah "
    "di permukaan datar, sejajar kamera, dan hindari bayangan/pantulan. Video "
    "menampilkan hasil deteksi, grayscale, Gaussian Blur, dan Canny."
)
webrtc_context = webrtc_streamer(
    key=f"coinvision-live-{settings_key}",
    video_frame_callback=video_callback,
    media_stream_constraints={
        "video": {"facingMode": {"ideal": "environment"}},
        "audio": False,
    },
    async_processing=True,
)
if webrtc_context.state.playing:
    st.caption(
        "Jika Anda mengubah parameter saat kamera berjalan, hentikan lalu "
        "tekan START kembali agar pengaturan baru digunakan."
    )


@st.fragment(run_every="1s")
def show_live_summary() -> None:
    snapshot = result_store.get_snapshot()
    if snapshot.frames_processed == 0:
        st.info("Tekan START untuk mulai memproses video kamera.")
        return

    st.subheader("Prediksi nominal saat ini")
    columns = st.columns(len(COIN_DENOMINATIONS) + 2)
    columns[0].metric("Jumlah koin", snapshot.coin_count)
    for index, denomination in enumerate(COIN_DENOMINATIONS, start=1):
        columns[index].metric(
            format_rupiah(denomination),
            snapshot.counts_by_denomination.get(denomination, 0),
        )
    columns[-1].metric("Estimasi total", format_rupiah(snapshot.estimated_total))
    if snapshot.unknown_count:
        st.caption(
            f"{snapshot.unknown_count} koin tidak dikenali dari pola visual "
            "dan tidak cocok dengan radius cadangan."
        )
    st.caption(
        "Angka diperbarui dari frame kamera terakhir dan merupakan estimasi "
        "heuristik; hitung serta verifikasi koin secara manual."
    )
    if snapshot.last_saved_path is not None:
        saved_filename = Path(snapshot.last_saved_path).name
        st.caption(f"Hasil deteksi otomatis tersimpan: `hasil/{saved_filename}`")
    if snapshot.annotated_image is not None:
        image_bgr = cv2.cvtColor(snapshot.annotated_image, cv2.COLOR_RGB2BGR)
        encoded, jpeg_image = cv2.imencode(".jpg", image_bgr)
        if not encoded:
            raise RuntimeError("Gambar hasil deteksi gagal dikonversi ke JPEG.")
        st.download_button(
            "Unduh foto hasil deteksi",
            data=jpeg_image.tobytes(),
            file_name="coinvision-hasil-deteksi.jpg",
            mime="image/jpeg",
            key="download-detected-image",
        )


show_live_summary()

with st.expander("Cara kerja dan keterbatasan"):
    st.markdown(
        """
        1. Video kamera diproses per frame menggunakan Grayscale dan Gaussian Blur.
        2. Canny ditampilkan sebagai konsep tahapan pada pipeline gambar; Hough
           Circle Transform mencari lingkaran pada citra grayscale yang diburamkan.
        3. Classifier HOG/SVM menyaring kandidat berdasarkan pola permukaan,
           termasuk tekstur dan ukiran pada contoh koin/non-koin berlabel.
           Model dilatih saat aplikasi mulai; tulisan tidak dibaca sebagai OCR.
        4. Pola visual pada area angka di tengah koin yang ukurannya
           dinormalisasi dibandingkan dengan contoh nominal. Jika pola kurang
           meyakinkan, radius piksel dibandingkan dengan radius cadangan dan
           harus berada dalam toleransi.
        5. Setelah deteksi stabil, satu gambar beranotasi disimpan ke folder
           hasil. Jumlah dan total tetap prediksi, bukan verifikasi nilai uang.

        Area koin dinormalisasi sehingga pengenalan pola angka tidak bergantung
        langsung pada diameter piksel, selama lingkaran utuh dan terlihat jelas.
        Seri/tahun koin lain dapat memiliki font, relief, atau desain berbeda
        dan belum tentu dikenali. Cadangan radius tetap bergantung pada jarak
        dan zoom kamera. Koin yang bertumpuk, miring, terpotong, berkilau, atau
        berada di latar ramai dapat salah terdeteksi. Dataset masih kecil.
        """
    )

st.caption(
    "Privasi: frame kamera diproses di komputer ini. Gambar beranotasi dari "
    "kejadian deteksi koin tersimpan otomatis di folder hasil; frame lain tidak disimpan."
)
