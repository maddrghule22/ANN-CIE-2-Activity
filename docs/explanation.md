# Beginner Explanation: Handwritten Digit Recognition using ANN

## 1. What is this project?

The project predicts one handwritten digit, from 0 to 9, from an image. This is useful in postal sorting, cheque processing and form digitisation. The application uses a feed-forward Artificial Neural Network (ANN), not a CNN.

## 2. What is an ANN?

An ANN is a group of connected mathematical units called neurons. A neuron receives inputs, multiplies them by learned **weights**, adds a learned **bias**, and applies an **activation function**. Hidden layers learn useful combinations of input patterns; the output layer chooses a class.

In this project the actual model is `64 → 128 → 64 → 10` for the current scikit-learn Digits backend. The optional TensorFlow route uses MNIST and `784 → 128 → 64 → 10`.

## 3. How does an image become input?

The uploaded image is converted to grayscale, inverted when necessary, cropped around non-background pixels, resized and centred. Pixel values are scaled to `[0, 1]`. The current fallback dataset contains 8×8 images, so that produces 64 features. Flattening changes a grid such as `[[0, 8], [16, 0]]` into `[0, 8, 16, 0]`.

## 4. How does prediction work?

`Image → preprocessing → input features → hidden layer 1 → hidden layer 2 → ten output neurons → argmax`. The largest output probability is displayed as the predicted digit. Probabilities are model outputs, not a promise that the answer is correct.

## 5. How does training work?

The dataset is split into training and test data. During training, the network makes a prediction, calculates loss, and adjusts weights using the Adam optimiser (TensorFlow route) or scikit-learn's Adam-based MLP solver. An epoch is one pass through the training data. The test set remains unseen during fitting and estimates generalisation.

## 6. Performance

Accuracy is correct predictions divided by all test predictions. A confusion matrix shows actual labels as rows and predicted labels as columns, helping reveal confusing pairs. Precision, recall and F1-score are also written to `outputs/classification_report.txt`.

## 7. Limitations

The fallback uses a small 8×8 dataset, while real uploaded images can have different handwriting, backgrounds or scale. Multiple digits, blank images and unclear strokes can be misclassified. A CNN trained on a larger image dataset would be a future improvement.

## 8. Important files

- `preprocessing.py`: shared image conversion and resizing.
- `model.py`: creates, saves and loads the ANN.
- `train.py`: loads data, trains, evaluates and saves artifacts.
- `predict.py`: command-line prediction for one image.
- `app.py`: Streamlit interface.
- `evaluate.py`: prints saved training results.
- `outputs/`: genuine metrics and charts.
- `models/`: saved model.
