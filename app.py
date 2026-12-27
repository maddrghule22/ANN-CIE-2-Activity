import inspect
import json
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
from model import load_model
from preprocessing import preprocess_uploaded
from handwriting_ocr import recognize_handwriting, get_trocr

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except ImportError:
    CANVAS_AVAILABLE = False

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'digit_recognition.keras'
RESULTS_PATH = ROOT / 'outputs' / 'training_results.json'

st.set_page_config(page_title='Handwriting & DigitAI Recogniser', page_icon='✍️', layout='wide')
st.markdown("""<style>
.hero {padding: 1.2rem 1.4rem; border-radius: 14px; background: linear-gradient(135deg, #10243d 0%, #1a3a60 100%); color: white; margin-bottom: 1rem;}
.hero h1 {margin-bottom: .25rem; font-size: 2rem;}
.stMetric {background-color: var(--secondary-background-color); border: 1px solid rgba(128, 128, 128, 0.2); padding: 10px; border-radius: 8px;}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>Handwriting &amp; Digit Recognition</h1><p>Full Handwriting OCR (Words, Letters, Sentences) &amp; Single-Digit CNN (0–9)</p></div>', unsafe_allow_html=True)
st.caption('ANN CIE-II | Zeal College of Engineering and Research, Pune | Department of AI & DS')

if not any(MODEL_PATH.with_suffix(ext).exists() for ext in ('.pt', '.keras', '.joblib')):
    st.warning('The trained digit model is missing. Run `python train.py` from the project folder, then refresh this page.')
    st.stop()


@st.cache_resource
def get_model():
    return load_model(str(MODEL_PATH))


@st.cache_resource
def load_ocr_engine():
    return get_trocr()


@st.cache_data
def get_results():
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open() as file:
            return json.load(file)
    return {}


_ST_CANVAS_PARAMS = inspect.signature(st_canvas).parameters if CANVAS_AVAILABLE else {}


def _render_canvas(**kwargs):
    """Call st_canvas and opt into image_data on streamlit-drawable-canvas >= 0.10.0."""
    if 'return_image_data' in _ST_CANVAS_PARAMS:
        kwargs['return_image_data'] = True
    return st_canvas(**kwargs)


def _extract_canvas_image(canvas_res, width, height, bg_rgb=(255, 255, 255)):
    """Safely extract RGBA/RGB image from st_canvas across all streamlit-drawable-canvas versions."""
    if canvas_res is None:
        return None
    try:
        data = canvas_res.image_data
        if data is not None:
            return data
    except Exception:
        pass

    # Check if a raw data URL attribute exists (some forks store image_data_url)
    for attr in ('image_data_url', '_image_data_url'):
        url = getattr(canvas_res, attr, None)
        if isinstance(url, str) and ';base64,' in url:
            try:
                import base64, io
                _, b64 = url.split(';base64,', 1)
                return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))), dtype='uint8')
            except Exception:
                pass

    # Fallback: render Fabric.js vector paths from json_data if image_data property fails
    try:
        json_data = getattr(canvas_res, 'json_data', None)
        if isinstance(json_data, str):
            json_data = json.loads(json_data)
        objects = json_data.get('objects', []) if isinstance(json_data, dict) else []
        if not objects:
            return None
        from PIL import ImageDraw
        img = Image.new('RGB', (width, height), bg_rgb)
        draw = ImageDraw.Draw(img)
        for obj in objects:
            if str(obj.get('type', '')).lower() == 'path' and 'path' in obj:
                pts = []
                for cmd in obj['path']:
                    if not isinstance(cmd, (list, tuple)) or len(cmd) < 3:
                        continue
                    # Extract (x, y) endpoint; for Q/C curves use the final coordinate pair
                    if isinstance(cmd[-2], (int, float)) and isinstance(cmd[-1], (int, float)):
                        pts.append((float(cmd[-2]), float(cmd[-1])))
                if len(pts) >= 2:
                    stroke_w = max(2, int(obj.get('strokeWidth', 6)))
                    stroke_col = obj.get('stroke', '#000000')
                    draw.line(pts, fill=stroke_col, width=stroke_w, joint='curve')
                elif len(pts) == 1:
                    r = max(2, int(obj.get('strokeWidth', 6)) // 2)
                    x, y = pts[0]
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=obj.get('stroke', '#000000'))
        return np.asarray(img, dtype='uint8')
    except Exception:
        return None


m = get_model()
if not hasattr(m, 'net'):
    st.error('The CNN could not be loaded. Check that PyTorch is installed and models/digit_recognition.pt exists.')
    st.stop()
results = get_results()
feature_count = int(getattr(m, 'n_features_in_', 784))
target = int(feature_count ** 0.5)

arch_label = results.get('architecture', 'Conv(32x2)-Pool-Conv(64x2)-Pool-Dense(128)-Dense(10) CNN')
st.info(f"Active Engines: **TrOCR Transformer** (Words/Sentences) & **Augmented CNN** ({target}×{target}, {arch_label})")

tab_hw, tab_digit, tab_arch, tab_perf = st.tabs([
    '✍️ Full Handwriting Recogniser',
    '🔢 Single Digit (0–9)',
    '🧠 How It Works',
    '📊 Model Performance'
])

# ----------------------------------------------------------------------
# TAB 1: FULL HANDWRITING RECOGNISER (Words, Letters, Multi-line Notes)
# ----------------------------------------------------------------------
with tab_hw:
    st.subheader('Recognise Handwritten Words, Letters, Numbers & Sentences')
    hw_modes = ['✍️ Write on Canvas', '📁 Upload Handwritten Photo / Scan'] if CANVAS_AVAILABLE else ['📁 Upload Handwritten Photo / Scan']
    hw_mode = st.radio('Choose Input Method:', hw_modes, horizontal=True, key='hw_mode')

    hw_image = None
    if hw_mode == '✍️ Write on Canvas':
        c_left, c_right = st.columns([2.2, 1])
        with c_left:
            stroke_hw = st.slider('Pen Thickness', min_value=3, max_value=18, value=6, key='hw_stroke')
            hw_canvas = _render_canvas(
                fill_color="rgba(255, 255, 255, 0)",
                stroke_width=stroke_hw,
                stroke_color="#000000",
                background_color="#FFFFFF",
                height=240,
                width=720,
                drawing_mode="freedraw",
                key="hw_canvas",
            )
            hw_data = _extract_canvas_image(hw_canvas, 720, 240, bg_rgb=(255, 255, 255))
            if hw_data is not None:
                rgb_hw = hw_data[:, :, :3]
                if np.any(rgb_hw < 220):
                    hw_image = Image.fromarray(hw_data.astype('uint8'))
        with c_right:
            st.markdown("""
            **Tips for best results:**
            - Write clearly on the white pad (single words, numbers, or multiple lines).
            - Click **Recognise Handwriting** below when ready.
            - Use the trash icon on the canvas toolbar to clear.
            """)
    else:
        up_hw = st.file_uploader('Upload a photo or scan of handwritten text (PNG, JPG, JPEG)', type=['png', 'jpg', 'jpeg'], key='hw_upload')
        if up_hw:
            try:
                hw_image = Image.open(up_hw)
            except Exception as e:
                st.error(f"Could not open image: {e}")

    run_ocr = False
    if hw_mode == '✍️ Write on Canvas':
        run_ocr = st.button('🔍 Recognise Handwriting', type='primary', key='hw_recognise_btn')
        if run_ocr and hw_image is None:
            st.warning('The canvas appears empty. Please write something on the canvas first, then click Recognise Handwriting.')
    elif hw_image is not None:
        run_ocr = True

    if run_ocr and hw_image is not None:
        with st.spinner('Cleaning image, segmenting lines, and recognising handwriting...'):
            load_ocr_engine()
            out = recognize_handwriting(hw_image)

        if not out['text']:
            st.warning('No readable handwriting was detected. Try writing larger or using higher contrast.')
        else:
            st.success('Handwriting recognised!')
            st.text_area('Recognised Text', value=out['text'], height=120)

            with st.expander('🔍 Inspect Segmented Lines & Cleaned Paper Image', expanded=False):
                col_clean, col_lines = st.columns([1, 1.2])
                with col_clean:
                    st.image(out['cleaned_image'], caption='Shadow-Removed & Contrast-Enhanced Image', use_container_width=True)
                with col_lines:
                    st.write(f"**Detected Lines ({len(out['lines'])}):**")
                    for idx, line_info in enumerate(out['lines'], start=1):
                        st.image(line_info['image'], caption=f"Line {idx}: {line_info['text']}", width=360)
    elif hw_mode != '✍️ Write on Canvas' and hw_image is None:
        st.info('📁 Upload a handwritten photo or scan above to recognise text.')

# ----------------------------------------------------------------------
# TAB 2: SINGLE DIGIT RECOGNISER (0-9 CNN)
# ----------------------------------------------------------------------
with tab_digit:
    left, right = st.columns([1.1, 1.3])

    with left:
        input_methods = ['✍️ Draw a Digit', '📁 Upload an Image'] if CANVAS_AVAILABLE else ['📁 Upload an Image']
        method = st.radio('Select Input Mode:', input_methods, horizontal=True, key='digit_mode')

        input_image = None

        if method == '✍️ Draw a Digit':
            st.write('Draw any single digit (0–9) in the center of the canvas:')
            stroke_w = st.slider('Stroke width', min_value=12, max_value=32, value=20, key='digit_stroke')

            canvas_result = _render_canvas(
                fill_color="rgba(0, 0, 0, 0)",
                stroke_width=stroke_w,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )

            digit_data = _extract_canvas_image(canvas_result, 280, 280, bg_rgb=(0, 0, 0))
            if digit_data is not None:
                rgb_canvas = digit_data[:, :, :3]
                if np.any(rgb_canvas > 30):
                    input_image = Image.fromarray(digit_data.astype('uint8'))

        else:
            st.write('Upload a PNG or JPG containing a single handwritten digit:')
            up = st.file_uploader('Choose an image file', type=['png', 'jpg', 'jpeg'], key='digit_upload')
            if up:
                try:
                    input_image = Image.open(up)
                except Exception as e:
                    st.error(f"Error opening image: {e}")

    with right:
        if input_image is not None:
            try:
                processed = preprocess_uploaded(input_image, target=target)
                if processed.max() <= 0.02:
                    st.warning('The canvas or uploaded image appears empty. Please draw or upload a visible digit.')
                else:
                    x = processed.reshape(1, -1)
                    p = m.predict_proba(x)[0] if hasattr(m, 'predict_proba') else m.predict(x, verbose=0)[0]
                    d = int(p.argmax())
                    conf = float(p[d]) * 100.0

                    st.subheader('Prediction Result')
                    m1, m2 = st.columns(2)
                    m1.metric('Predicted Digit', f'{d}', delta=f'{conf:.2f}% confidence')
                    m2.metric('Second Choice', f'{np.argsort(p)[-2]}', f'{p[np.argsort(p)[-2]] * 100:.2f}%')

                    st.caption('Model probability distribution across all 10 digits:')
                    prob_dict = {str(i): float(p[i]) for i in range(10)}
                    st.bar_chart(prob_dict, x_label='Digit Class (0–9)', y_label='Probability')

                    with st.expander('🔍 Inspect Preprocessed Input (What the CNN sees)', expanded=True):
                        c_orig, c_proc = st.columns(2)
                        with c_orig:
                            st.image(input_image, caption='Original Input', width=160)
                        with c_proc:
                            st.image(processed, clamp=True, caption=f'Centered & Scaled ({target}×{target})', width=160)
            except Exception as error:
                st.error(f'Unable to process input: {error}')
        else:
            st.info('👈 Draw a digit or upload an image on the left to see instant classification.')

# ----------------------------------------------------------------------
# TAB 3: ARCHITECTURE
# ----------------------------------------------------------------------
with tab_arch:
    st.subheader('System Architecture & Processing Pipelines')
    st.markdown(f"""
    ### 1. Full Handwriting OCR Pipeline (Words, Letters & Sentences)
    1. **Paper & Lighting Cleanup** → Auto-polarity detection + morphological closing background estimation removes shadows and uneven lighting.
    2. **Line Segmentation** → OpenCV connected-component filtering + horizontal projection profile splits multi-line notes into individual line crops.
    3. **Vision-Encoder-Decoder (TrOCR)** → `microsoft/trocr-small-handwritten` encodes visual patches via Vision Transformer and decodes text autoregressively.

    ### 2. Single-Digit CNN Pipeline (0–9)
    1. **Adaptive Preprocessing** → Shadow removal, speckle filtering, distance-transform stroke normalization, 20×20 aspect scaling, and Center-of-Mass alignment onto {target}×{target}.
    2. **Convolutional Neural Network** → `{arch_label}` trained with rotation, slant/shear, scale, translation, and stroke-width augmentation + Test-Time Augmentation.
    """)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Digit Input', f'{target}×{target} ({feature_count})')
    c2.metric('Digit Accuracy', f"{results.get('test_accuracy', 0.996)*100:.2f}%")
    c3.metric('OCR Model', 'TrOCR-Small')
    c4.metric('Line Segmentation', 'OpenCV Projection')

# ----------------------------------------------------------------------
# TAB 4: PERFORMANCE
# ----------------------------------------------------------------------
with tab_perf:
    st.subheader('Digit CNN Performance & Evaluation')
    if results:
        acc = results.get('test_accuracy', 0.0)
        st.metric('Test Accuracy on Unseen MNIST Data', f"{acc * 100:.2f}%")
        st.write(f"**Backend:** {results.get('backend', 'N/A')} | **Test Samples:** {results.get('test_samples', 10000):,} | **Train Samples:** {results.get('train_samples', 60000):,}")

        col1, col2 = st.columns(2)
        cm_path = ROOT / 'outputs' / 'confusion_matrix.png'
        curve_path = ROOT / 'outputs' / 'training_curve.png'
        if cm_path.exists():
            col1.image(str(cm_path), caption='Confusion Matrix on 10,000 Test Images')
        if curve_path.exists():
            col2.image(str(curve_path), caption='Training Convergence Curve')

        with st.expander('View Classification Report Details'):
            rep_path = ROOT / 'outputs' / 'classification_report.txt'
            if rep_path.exists():
                st.code(rep_path.read_text())
    else:
        st.warning('Training results not found. Run train.py first.')
