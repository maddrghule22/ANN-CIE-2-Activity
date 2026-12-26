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
