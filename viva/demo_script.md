# 3–5 Minute Live Demonstration Script

1. “My project is Handwritten Digit Recognition using an Artificial Neural Network. It accepts one digit image and predicts a class from 0 to 9.”
2. Show the dashboard. Point out the three tabs: prediction, ANN explanation and measured performance.
3. Upload a clear single-digit PNG/JPG. Explain that the image is converted to grayscale, cropped, centred, resized and normalised.
4. Point to the predicted digit and probability chart. Say: “The ten output neurons represent digits 0 to 9. The largest output is selected, but it is still a model estimate.”
5. Expand the preprocessed image and explain that this is the actual input representation.
6. Open “How the ANN works”. Explain `64 → 128 → 64 → 10` for the verified fallback model, ReLU in hidden layers and Softmax at the output.
7. Open “Performance”. State the exact measured test accuracy shown on screen and explain that it comes from held-out data. Briefly explain the confusion matrix.
8. Close: “The project demonstrates the complete pipeline from image preprocessing to ANN prediction and evaluation. Its main limitation is the small 8×8 educational dataset; a larger MNIST/CNN system could improve real-world robustness.”
