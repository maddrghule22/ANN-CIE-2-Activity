import os, json
import numpy as np
from PIL import Image, ImageDraw
from model import load_model
from preprocessing import preprocess_array
from predict import predict


def _create_digit_img(d, style='white_bg', stroke_width=16, slant_deg=0.0, shadow=False, variant=False):
    bg = (255, 255, 255) if style == 'white_bg' else (0, 0, 0)
    color = (0, 0, 0) if style == 'white_bg' else (255, 255, 255)
    im = Image.new('RGB', (200, 200), bg)
    draw = ImageDraw.Draw(im)
    w = stroke_width

    if d == 0:
        draw.ellipse([45, 35, 155, 165], outline=color, width=w)
    elif d == 1:
        if variant:
            # Serif 1 with top flag and base
            draw.line([(105, 35), (105, 165)], fill=color, width=w)
            draw.line([(105, 35), (72, 65)], fill=color, width=w)
            draw.line([(72, 165), (138, 165)], fill=color, width=w)
        else:
            draw.line([(100, 35), (100, 165)], fill=color, width=w)
    elif d == 2:
        draw.line([(45, 55), (100, 35), (155, 55), (45, 165), (155, 165)], fill=color, width=w)
    elif d == 3:
        draw.line([(45, 35), (145, 35), (100, 95), (150, 125), (55, 165)], fill=color, width=w)
    elif d == 4:
        if variant:
            # Open-top 4
            draw.line([(65, 35), (65, 105), (145, 105)], fill=color, width=w)
            draw.line([(135, 35), (135, 165)], fill=color, width=w)
        else:
            draw.line([(135, 35), (55, 120), (165, 120)], fill=color, width=w)
            draw.line([(135, 75), (135, 165)], fill=color, width=w)
    elif d == 5:
        draw.line([(145, 35), (55, 35), (55, 95), (145, 110), (125, 165), (45, 155)], fill=color, width=w)
    elif d == 6:
        draw.ellipse([50, 85, 150, 165], outline=color, width=w)
        draw.line([(120, 35), (60, 100), (52, 125)], fill=color, width=w)
    elif d == 7:
        draw.line([(45, 35), (155, 35), (75, 165)], fill=color, width=w)
        if variant:
            # European 7 with horizontal crossbar
            draw.line([(85, 100), (140, 100)], fill=color, width=max(3, w - 2))
    elif d == 8:
        draw.ellipse([55, 35, 145, 95], outline=color, width=max(4, w - 2))
        draw.ellipse([45, 95, 155, 165], outline=color, width=max(4, w - 2))
    elif d == 9:
        draw.ellipse([45, 35, 155, 110], outline=color, width=w)
        draw.line([(145, 90), (135, 165)], fill=color, width=w)

    if slant_deg != 0.0:
        im = im.rotate(slant_deg, resample=Image.Resampling.BILINEAR, fillcolor=bg)

    if shadow:
        arr = np.asarray(im, dtype=np.float32)
        # Simulate uneven paper lighting gradient + subtle camera grain
        grad = np.linspace(0.55, 1.0, 200)[None, :, None]
        noise = np.random.default_rng(42 + d).normal(0, 6, arr.shape)
        arr = np.clip(arr * grad + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)

    return im


def run_comprehensive_tests():
    print("=" * 68)
    print("     HANDWRITTEN DIGIT RECOGNITION (CNN) - MULTI-STYLE TEST SUITE")
    print("=" * 68)

    print("\n[1/3] Loading Model from 'models/digit_recognition'...")
    m = load_model('models/digit_recognition.pt')
    n_features = getattr(m, 'n_features_in_', 784)
    print(f"  -> Model loaded: {type(m).__name__} (Input features: {n_features})")

    print("\n[2/3] Evaluating on 1,000 held-out MNIST test samples...")
    with np.load('datasets/mnist.npz') as data:
        x_test, y_test = data['x_test'][:1000], data['y_test'][:1000]

    x_proc = preprocess_array(x_test)
    probs = m.predict_proba(x_proc) if hasattr(m, 'predict_proba') else m.predict(x_proc, verbose=0)
    preds = probs.argmax(axis=1)
    acc = float(np.mean(preds == y_test)) * 100.0
    print(f"  -> Accuracy on 1,000 MNIST test samples: {acc:.2f}%")

    print("\n[3/3] Testing across diverse real-world handwriting styles (0 to 9)...")
    os.makedirs('tests/sample_digits', exist_ok=True)

    test_cases = [
        ('Standard Pen on White Paper', dict(style='white_bg', stroke_width=16)),
        ('Thin Ballpoint Pen (width=4)', dict(style='white_bg', stroke_width=4)),
        ('Thick Marker (width=26)', dict(style='white_bg', stroke_width=26)),
        ('Slanted / Italic Handwriting (+16 deg)', dict(style='white_bg', stroke_width=14, slant_deg=16.0)),
        ('Tilted Handwriting (-16 deg)', dict(style='white_bg', stroke_width=14, slant_deg=-16.0)),
        ('Uneven Shadowed Paper Photo', dict(style='white_bg', stroke_width=12, shadow=True)),
        ('Alternative Styles (Crossed 7, Open 4, Serif 1)', dict(style='white_bg', stroke_width=14, variant=True)),
        ('Chalk / Dark Canvas', dict(style='dark_bg', stroke_width=16)),
    ]

    total_correct = 0
    total_cases = 0

    for idx, (category, kwargs) in enumerate(test_cases):
        print(f"\n  --- Category: {category} ---")
        correct = 0
        for d in range(10):
            path = f"tests/sample_digits/cat_{idx}_digit_{d}.png"
            _create_digit_img(d, **kwargs).save(path)
            pred, conf, _ = predict(path)
            matched = (pred == d)
            if matched:
                correct += 1
            status = "PASS" if matched else "FAIL"
            print(f"    Digit {d} -> Predicted: {pred} ({conf*100:5.1f}%) [{status}]")
        print(f"    Score: {correct}/10 ({correct*10}%)")
        total_correct += correct
        total_cases += 10

    print("\n" + "=" * 68)
    print(f"  OVERALL MULTI-STYLE SCORE: {total_correct}/{total_cases} ({total_correct/total_cases*100:.1f}%)")
    print("=" * 68)


if __name__ == '__main__':
    run_comprehensive_tests()
