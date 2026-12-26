import sys, json, os
from PIL import Image
from model import load_model
from preprocessing import preprocess_uploaded

def predict(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    m = load_model('models/digit_recognition.keras')
    target = int(getattr(m, 'n_features_in_', 784) ** 0.5)
    img = Image.open(image_path)
    proc = preprocess_uploaded(img, target=target)
    x = proc.reshape(1, -1)
    p = m.predict_proba(x)[0] if hasattr(m, 'predict_proba') else m.predict(x, verbose=0)[0]
    pred = int(p.argmax())
    return pred, float(p[pred]), p.tolist()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    d, conf, probs = predict(sys.argv[1])
    print(json.dumps({
        'predicted_digit': d,
        'confidence': round(conf * 100, 2),
        'probabilities': [round(float(prob), 4) for prob in probs]
    }, indent=2))
