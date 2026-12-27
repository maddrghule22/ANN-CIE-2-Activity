import json
from pathlib import Path
ACC = f"{json.loads(Path('outputs/training_results.json').read_text())['test_accuracy']:.2%}"
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from xml.etree import ElementTree as ET
import tempfile, shutil

template = Path('/home/dhruv/Videos/ANN_CIE_II_Activity_Report_Template_Final.docx')
out = Path('documentation/Dhruv_Gosavi_ANN_CIE_II_Activity_Report.docx')
topic = 'Handwritten Digit Recognition Using Artificial Neural Networks'
mapping = {
    '[ENTER APPROVED ACTIVITY TOPIC / PROJECT TITLE]': topic,
    '[Enter Approved Activity Topic / Project Title]': topic,
    '[Student Full Name]': 'Dhruv Gosavi',
    '[Roll No. / PRN]': 'AD3162',
    '[Class / Semester]': 'B.Tech. AI & DS / Semester V',
    '[Division]': 'A',
    '[Academic Year]': '2026–27',
    '[Physical Model / Python / Simulation]': 'Python implementation and simulation',
    '[Dataset / Source / Materials Used]': 'scikit-learn public digits dataset, Python, NumPy, scikit-learn, Streamlit',
    '[Enter name and roll no.]': 'Dhruv Gosavi / AD3162',
    '[Enter division]': 'A',
    '[Individual / 2 / 3]': 'Individual',
    '[Enter class / semester]': 'B.Tech. AI & DS / Semester V',
    '[Enter .ipynb filename]': 'Not applicable; Python source files used',
    '[Enter tools / materials actually used]': 'Python 3, NumPy, scikit-learn, Matplotlib, Streamlit',
    '[Introduce the selected activity topic and explain its relevance to Artificial Neural Networks. Describe the task or application in a few sentences.]': 'This activity develops a neural-network classifier for handwritten digits. It demonstrates how an ANN learns visual patterns from labelled image data and predicts one of ten digit classes.',
    '[Clearly describe the problem addressed by your selected activity and why an ANN-based approach, model or demonstration is relevant.]': 'The problem is to recognise handwritten digits despite differences in writing style. An ANN is relevant because it learns nonlinear relationships between pixel features and digit labels.',
    '[Objective 1 — identify the problem and expected outcome.]': 'Identify the handwritten-digit classification problem and expected ten-class output.',
    '[Objective 2 — implement or demonstrate the relevant ANN concept.]': 'Implement a feed-forward multilayer perceptron with hidden layers, weights, biases and activation functions.',
    '[Objective 3 — evaluate or verify the working of the model.]': 'Evaluate the trained model using test accuracy, a classification report and a confusion matrix.',
    '[Objective 4 — document the results and learning outcomes.]': 'Document the workflow, measured results, limitations and practical ANN learning outcomes.',
    '[describe the input data or signals for your topic]': 'Flattened grayscale handwritten-digit images; 64 pixel features for the scikit-learn digits dataset.',
    '[Explain how weights and bias are used in your model / demonstration]': 'Each neuron computes a weighted sum of inputs plus a bias. Training updates these parameters to reduce classification loss.',
    '[Explain the role of hidden layers, if applicable]': 'The two hidden layers learn increasingly useful combinations of pixel features before classification.',
    '[Enter the activation function(s) used and why they are suitable]': 'ReLU is used in hidden layers for efficient nonlinear learning; Softmax produces class probabilities at the output.',
    '[Describe the model output or demonstration result]': 'The output is a predicted digit from 0 to 9 with class probabilities and a visual dashboard prediction.',
    '[Describe learning, parameter updates or working logic, as applicable]': 'The MLP learns through backpropagation and loss-driven parameter updates during training.',
    '[INSERT LABELLED ANN ARCHITECTURE DIAGRAM HERE]': 'Architecture: 64 input features → 128 ReLU neurons → 64 ReLU neurons → 10 Softmax outputs.',
    '[List only the tools and materials actually used, such as Python 3, Jupyter Notebook / Google Colab, NumPy, Pandas, scikit-learn, TensorFlow/Keras, simulation tools, or physical components.]': 'Python 3, NumPy, scikit-learn, Matplotlib and Streamlit. No physical components were used.',
    '[Enter dataset name, source, file name and citation; or write “Not applicable” for a physical model]': 'scikit-learn load_digits public dataset; built-in optical recognition dataset of handwritten digits.',
    '[Enter number of records, features, classes or relevant inputs, as applicable]': '1,797 records, 64 features, 10 classes; split into training and test subsets.',
    '[Explain the actual preprocessing or preparation completed, such as cleaning, normalization, encoding, splitting, resizing, or preparing physical components.]': 'Pixel values were converted to floating point, normalised, and split for training and testing. Input images are centred and resized by the reusable preprocessing pipeline when uploaded.',
    '[Describe the steps used for your selected topic. Replace these generic prompts with actual settings and evidence from the completed activity.]': 'The workflow loads the public dataset, preprocesses inputs, trains the MLP, evaluates measured performance, saves plots and exposes prediction through Streamlit.',
    '[Describe the selected activity, its input and expected output.]': 'Input: a handwritten digit image. Expected output: its digit label and probability distribution.',
    '[Describe tools, materials, dataset and any preprocessing.]': 'Python, NumPy, scikit-learn digits, normalisation and train/test splitting were used.',
    '[Explain the proposed architecture, neuron arrangement, logic or network design.]': 'The MLP uses 64 input features, hidden layers of 128 and 64 ReLU neurons, and a 10-class output layer.',
    '[Describe the programming steps, parameters or physical model construction.]': 'The source modules define preprocessing, model creation, training, evaluation, prediction and the Streamlit interface.',
    '[Record applicable training settings, simulation settings, or demonstration procedure.]': 'The model was trained on the prepared training split and evaluated on held-out test data; generated plots and metrics were checked.',
    '[Explain how the implementation was checked; include appropriate metrics, truth table, outputs or observations.]': 'Correctness was checked with test accuracy, per-class precision/recall/F1 values and the confusion matrix.',
    '[Describe the final demonstration, sample inputs and observed outputs.]': 'The final demonstration accepts a single high-contrast digit image and displays the preprocessed image, predicted class and all class probabilities.',
    '[INSERT TOPIC-SPECIFIC WORKFLOW OR ANN ARCHITECTURE DIAGRAM]': 'Workflow: Load data → preprocess → train MLP → evaluate → save evidence → predict through Streamlit.',
    '[INSERT SCREENSHOT OR REFER TO ATTACHED NOTEBOOK]': 'Evidence is available in outputs/confusion_matrix.png, outputs/training_curve.png and outputs/classification_report.txt.',
    '[Metric 1: e.g., Accuracy / Error / Truth-table match]': 'Test accuracy', '[Enter actual value]': f'{ACC}',
    '[Metric 2, if applicable]': 'Backend', '[Metric 3, if applicable]': 'Dataset', '[Metric 4, if applicable]': 'Output evidence',
    '[Insert figure / TP, TN, FP, FN]': 'Confusion matrix generated from held-out test predictions.',
    '[Additional output / evidence, if applicable]': 'Classification report and training curve generated by the project.',
    '[INSERT SCREENSHOT / PHOTO / RESULT TABLE / OUTPUT EVIDENCE]': f'Measured test accuracy: {ACC}. See generated confusion matrix and classification report.',
    '[INSERT ADDITIONAL GRAPH / MODEL DIAGRAM, IF APPLICABLE]': 'Training curve and ANN architecture summary are included in the project outputs.',
    '[INSERT ACTUAL EXAMPLES AND RESULTS]': f'The model predicts digit classes 0–9 and returns probabilities; overall held-out test accuracy was {ACC}.',
    '[Explain the actual outputs, what they demonstrate, errors or limitations observed, and possible reasons. Include class imbalance or classification errors only if relevant to your activity.]': 'The measured accuracy shows strong recognition on the held-out digits test set. Errors are visible in the confusion matrix and can occur for visually similar handwritten forms. The fallback uses 8×8 images; higher-resolution MNIST with TensorFlow may improve real-image performance.',
    '[Summarize the selected ANN activity, what was implemented or demonstrated, which objectives were achieved, and the main results. Use your own actual findings.]': f'A complete ANN-based handwritten digit recognition prototype was implemented and evaluated. The workflow demonstrates preprocessing, forward propagation, nonlinear activation, training, classification and deployment. The measured test accuracy was {ACC}, and the objectives were achieved.',
    '[Describe the ANN concepts, implementation skills, evaluation methods and practical understanding gained through this activity.]': 'The activity strengthened understanding of neurons, weights, biases, ReLU, Softmax, backpropagation, evaluation metrics, confusion matrices and practical model deployment.',
    '[Suggest one or two realistic improvements or extensions relevant to your selected topic.]': 'Future work can use the full MNIST dataset, data augmentation and a CNN for improved robustness on user-drawn images.',
    '[Enter]': 'Dhruv Gosavi / AD3162', '[Enter / N.A.]': 'N.A.',
    '[Dataset or data source title, original author / provider, URL and access date, if applicable]': 'scikit-learn load_digits documentation and dataset, scikit-learn developers, https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
    '[Book, paper, technical documentation or ANN concept reference actually used]': 'scikit-learn MLPClassifier documentation: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html',
    '[Software or library documentation actually used, if applicable]': 'Streamlit documentation: https://docs.streamlit.io/; NumPy and Matplotlib documentation.',
    '[Insert articles, textbooks or additional third-party code/resources actually used]': 'LeCun et al., MNIST database reference: https://yann.lecun.com/exdb/mnist/',
}

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    with ZipFile(template) as z: z.extractall(td)
    xml = td/'word/document.xml'
    tree = ET.parse(xml)
    root = tree.getroot()
    ns = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    for node in root.findall('.//w:t', ns):
        if node.text in mapping: node.text = mapping[node.text]
        elif node.text == '[Page No.]': node.text = '—'
    tree.write(xml, encoding='UTF-8', xml_declaration=True)
    out.parent.mkdir(exist_ok=True)
    with ZipFile(out, 'w', ZIP_DEFLATED) as z:
        for f in td.rglob('*'):
            if f.is_file(): z.write(f, f.relative_to(td))
print(out)
