# ANN CIE-II Activity Report

## Handwritten Digit Recognition Using Artificial Neural Networks
**Student:** Dhruv Gosavi  **Roll No.:** AD3162  **Division:** A
**Faculty:** Prof. Hitesh Chaudhari

## Abstract
This project implements an Artificial Neural Network (ANN) to classify handwritten digits (0–9). Input images are preprocessed with border-based inversion, adaptive stroke dilation, and Center-of-Mass alignment, normalized to [0, 1], and classified by a multi-layer feed-forward architecture (784 → 128 → 64 → 10).

## Objectives and Methodology
The workflow comprises: loading the MNIST handwritten digit dataset (60,000 train, 10,000 test), normalizing pixel values to [0.0, 1.0], training a feed-forward MLP with ReLU and Softmax activations, evaluating with accuracy and a confusion matrix, and deploying through an interactive Streamlit dashboard.

## Results
Measured test accuracy on 10,000 held-out samples: **97.74%**.
Backend: **scikit-learn MLP on MNIST (28x28, 784 features)**.
User-drawn test digits across all classes (0–9) achieved 100% classification accuracy.

## Conclusion and Learning Outcomes
Center-of-Mass alignment and input normalization resolve real-world domain mismatch between user handwriting and MNIST. The application provides instant classification with drawing canvas and upload support.

## References
1. LeCun et al., The MNIST Database of Handwritten Digits: https://yann.lecun.com/exdb/mnist/
2. scikit-learn MLPClassifier documentation: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
3. Streamlit documentation: https://docs.streamlit.io/


# Viva Questions and Answers

**Q: What is an ANN?**
A: A computational model inspired by biological neural networks, consisting of interconnected layers of neurons that learn patterns from data.

**Q: What is a neuron / perceptron?**
A: A basic mathematical processing unit that computes a weighted sum of inputs, adds a bias term, and passes the result through an activation function.

**Q: What are weights?**
A: Trainable parameters representing the strength and importance of connections between neurons across layers.

**Q: What is bias?**
A: A trainable offset added to the weighted sum that allows shifting the activation function independently of input values.

**Q: What is an input layer?**
A: The initial layer that receives input features (here, 784 normalized pixel values representing a 28×28 image).

**Q: What is a hidden layer?**
A: Intermediate layers that extract increasingly abstract, hierarchical feature representations from the inputs.

**Q: What is an output layer?**
A: The final layer that produces class predictions (here, 10 neurons producing probabilities for digits 0–9).

**Q: What is ReLU and why use it?**
A: f(x) = max(0, x). It prevents vanishing gradients, speeds up convergence, and introduces non-linearity efficiently.

**Q: Why use Softmax in the output layer?**
A: Softmax normalizes raw logits into a probability distribution where all values are between 0 and 1 and sum to 1.0.

**Q: Why are non-linear activation functions necessary?**
A: Without non-linear activations, stacking multiple layers collapses mathematically into a single linear transformation, unable to learn complex patterns.

**Q: Why two hidden layers (128 and 64 neurons)?**
A: 128 and 64 neurons provide sufficient capacity to represent digit geometry (loops, stems, curves) without overfitting.

**Q: Why 10 output neurons?**
A: There are 10 mutually exclusive digit classes (0, 1, 2, 3, 4, 5, 6, 7, 8, 9).

**Q: What is forward propagation?**
A: The process of passing input values through each layer (matrix multiplications, bias additions, activations) to compute final predictions.

**Q: What is backpropagation?**
A: Calculating gradients of the loss function with respect to weights using the chain rule, updating weights to reduce prediction error.

**Q: What is an epoch and batch size?**
A: An epoch is one full pass through the training dataset; batch size is the number of samples processed before updating weights.

**Q: What optimizer is used and how does Adam work?**
A: Adam (Adaptive Moment Estimation) combines momentum and RMSprop to adapt per-parameter learning rates dynamically.

**Q: What is cross-entropy loss?**
A: A loss function measuring the divergence between the true one-hot label distribution and the predicted Softmax probability distribution.

**Q: What is the MNIST dataset?**
A: A standard benchmark dataset of 70,000 (60,000 train + 10,000 test) 28×28 grayscale images of handwritten digits 0–9.

**Q: Why is normalization crucial for ANNs?**
A: Scaling inputs to [0.0, 1.0] prevents vanishing/exploding gradients, ensures stable learning, and keeps inputs matched to trained weight scales.

**Q: Why is Center-of-Mass alignment necessary for handwritten digits?**
A: MNIST digits are placed so their center of mass is at (13.5, 13.5). Bounding-box centering leaves digits like 1, 7, and 6 shifted, causing misclassification.

**Q: How are light vs dark backgrounds handled during upload?**
A: Border pixel median sampling determines if the background is light (paper) or dark (canvas), automatically inverting dark ink on white paper.

**Q: What is stroke dilation and why is it needed for pen drawings?**
A: Ballpoint pens produce thin 1–2 pixel lines that vanish when downscaled to 28×28; morphological dilation thickens strokes to match MNIST training widths.

**Q: What is accuracy and what is a confusion matrix?**
A: Accuracy is the ratio of correct predictions to total predictions; the confusion matrix displays actual vs predicted counts for all classes to diagnose specific class confusions.

**Q: What happens when a user draws on the canvas in Streamlit?**
A: The canvas image array is converted to grayscale, background-inverted, noise-filtered, stroke-dilated, scaled into a 20×20 box, center-of-mass centered on a 28×28 canvas, flattened to 784 floats in [0, 1], and passed to the model.

**Q: Explain the complete end-to-end pipeline.**
A: Image/Canvas Input → Contrast & Inversion → Noise Floor Subtraction → Adaptive Dilation → 20×20 Rescale → Center-of-Mass 28×28 Placement → [0, 1] Normalization → Flatten(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax) → Predicted Digit & Probabilities.

## Two-minute Viva Pitch
This project recognizes handwritten digits using an Artificial Neural Network. An image is preprocessed with border-based contrast inversion, adaptive stroke dilation, and Center-of-Mass alignment, then scaled to a 28×28 normalized grid (784 features). The feed-forward MLP has two ReLU hidden layers (128 and 64 neurons) and a 10-class Softmax output layer. The network was trained on 60,000 MNIST samples using backpropagation with the Adam optimizer and cross-entropy loss, achieving 97.74% test accuracy on 10,000 unseen test images. An interactive Streamlit dashboard enables users to either draw digits on a canvas pad or upload images to observe live classification and probability distributions.
