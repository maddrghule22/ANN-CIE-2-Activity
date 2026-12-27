import json
from pathlib import Path
ACC = f"{json.loads(Path('outputs/training_results.json').read_text())['test_accuracy']:.2%}"
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

OUT = 'presentation/ANN_CIE_II_Presentation.pptx'
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
NAVY=RGBColor(247,249,252); CARD=RGBColor(255,255,255); TEAL=RGBColor(0,145,140); PURPLE=RGBColor(76,88,180); WHITE=RGBColor(24,35,52); MUTED=RGBColor(92,108,128); AMBER=RGBColor(201,132,24)

def box(s,x,y,w,h,fill=None,line=None,r=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh=s.shapes.add_shape(r, Inches(x), Inches(y), Inches(w), Inches(h)); sh.fill.solid(); sh.fill.fore_color.rgb=fill or NAVY; sh.line.color.rgb=line or fill or NAVY; return sh
def text(s,txt,x,y,w,h,size=18,color=WHITE,bold=False,align=PP_ALIGN.LEFT,font='Aptos'):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=sh.text_frame; tf.clear(); tf.word_wrap=True; tf.margin_left=Inches(.08); tf.margin_right=Inches(.08); tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    p=tf.paragraphs[0]; p.text=txt; p.alignment=align; p.font.name=font; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=color; return sh
def base(title,num):
    s=prs.slides.add_slide(prs.slide_layouts[6]); bg=s.background.fill; bg.solid(); bg.fore_color.rgb=NAVY
    text(s,title,.75,.42,11.5,.5,28,WHITE,True); box(s,.75,1.05,11.8,.025,TEAL,TEAL,MSO_SHAPE.RECTANGLE)
    text(s,'ZEAL COLLEGE OF ENGINEERING AND RESEARCH • AI & DS • ANN CIE-II',.75,7.12,10,.2,9,MUTED); text(s,str(num),12.3,7.08,.35,.25,10,TEAL,True,PP_ALIGN.RIGHT); return s
def card(s,title,body,x,y,w,h,accent=TEAL):
    box(s,x,y,w,h,CARD,accent); text(s,title,x+.15,y+.12,w-.3,.3,14,accent,True); text(s,body,x+.15,y+.52,w-.3,h-.62,13,WHITE)
def node_pattern(s):
    for x,y in [(10.8,1.8),(11.8,2.5),(10.7,3.3),(12.2,4.0),(11.1,4.8)]:
        box(s,x,y,.16,.16,TEAL,TEAL,MSO_SHAPE.OVAL)

# 1
s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=NAVY; node_pattern(s)
text(s,'ZEAL • AI & DS',.75,.48,2,.25,12,TEAL,True); text(s,'ANN / CIE-II',10.7,.48,1.8,.25,12,TEAL,True,PP_ALIGN.RIGHT)
text(s,'HANDWRITTEN\nDIGIT RECOGNITION',.75,1.65,8.6,1.35,34,WHITE,True); text(s,'USING ARTIFICIAL NEURAL NETWORKS',.8,3.18,7.8,.45,20,TEAL,True); box(s,.8,3.82,1.15,.04,TEAL,TEAL,MSO_SHAPE.RECTANGLE); text(s,'A machine learning system that recognizes digits from images',.8,4.08,7.4,.45,16,MUTED)
text(s,'Dhruv Gosavi\nAD3162 • Division A\nT.Y. AI & DS  |  Academic Year 2026–27\nZeal College of Engineering and Research, Pune\nFaculty: Prof. Hitesh Chaudhari',.8,5.25,6.8,1.25,13,WHITE)
text(s,'INPUT',9.5,2.0,1,.25,11,TEAL,True,PP_ALIGN.CENTER); text(s,'LEARN',10.85,3.0,1,.25,11,PURPLE,True,PP_ALIGN.CENTER); text(s,'OUTPUT',11.9,4.65,1,.25,11,TEAL,True,PP_ALIGN.CENTER)

# 2
s=base('Problem Statement & Objectives',2); card(s,'PROBLEM STATEMENT','Handwritten digits vary in style, shape, size and stroke. Rule-based methods struggle with these variations.\n\nAn ANN learns patterns from labelled digit images and predicts the represented digit.',.8,1.45,6.2,3.7,PURPLE)
card(s,'OBJECTIVES','• Recognize digits from 0 to 9\n• Train an understandable ANN\n• Evaluate on unseen test data\n• Demonstrate a working prediction interface',7.3,1.45,5.2,2.5,TEAL)
box(s,7.3,4.25,5.2,1.15,NAVY,TEAL); text(s,'EXPECTED OUTPUT',7.55,4.43,2,.25,12,TEAL,True); text(s,'Input: handwritten digit image   →   Output: predicted digit (0–9)',7.55,4.78,4.6,.4,15,WHITE,True)

# 3
s=base('How Does an Artificial Neural Network Work?',3); card(s,'KEY CONCEPTS','Input: data provided to the model\nWeights: importance of each input\nBias: trainable offset\nActivation: adds non-linearity\nTraining: reduces prediction error',.8,1.45,4.15,4.3,TEAL)
text(s,'INPUT\nPIXELS',5.35,2.05,1.35,.65,16,TEAL,True,PP_ALIGN.CENTER); text(s,'HIDDEN\nPATTERNS',7.2,2.05,1.6,.65,16,PURPLE,True,PP_ALIGN.CENTER); text(s,'OUTPUT\nDIGIT',9.55,2.05,1.45,.65,16,TEAL,True,PP_ALIGN.CENTER)
for x in [5.8,6.1,6.4]: box(s,x,3.15,.18,.18,TEAL,TEAL,MSO_SHAPE.OVAL)
for x in [7.55,7.95,8.35]: box(s,x,3.15,.18,.18,PURPLE,PURPLE,MSO_SHAPE.OVAL)
for x in [9.85,10.25,10.65]: box(s,x,3.15,.18,.18,TEAL,TEAL,MSO_SHAPE.OVAL)
text(s,'Image pixels  →  learn patterns  →  digit class',5.15,3.75,6,.35,15,WHITE,True,PP_ALIGN.CENTER)
box(s,5.15,4.55,6.65,1.05,CARD,PURPLE); text(s,'z = Σ wᵢxᵢ + b        a = f(z)',5.35,4.78,6.2,.38,22,WHITE,True,PP_ALIGN.CENTER); text(s,'Inputs are multiplied by weights, bias is added, and activation produces the neuron output.',5.35,5.8,6.2,.45,13,MUTED,False,PP_ALIGN.CENTER)

# 4
s=base('System Architecture & Workflow',4); text(s,'PROCESSING PIPELINE',.8,1.35,3,.3,13,TEAL,True)
steps=[('01','INPUT IMAGE','One uploaded digit'),('02','PREPROCESSING','Grayscale • crop • resize • normalize'),('03','ANN MODEL','64 → 128 → 64 → 10'),('04','PREDICTION','Most likely digit 0–9')]
for i,(n,t,b) in enumerate(steps):
    x=.8+i*3.08; card(s,n+'  '+t,b,x,2.15,2.65,1.65,[TEAL,PURPLE,PURPLE,TEAL][i]);
    if i<3: text(s,'→',x+2.68,2.65,.35,.35,24,TEAL,True,PP_ALIGN.CENTER)
text(s,'The application accepts an uploaded image, converts it into numerical features, and sends those features through the trained ANN.',1.15,4.75,11,.55,17,WHITE,False,PP_ALIGN.CENTER)

# 5
s=base('Tools & Methodology',5); text(s,'TECH STACK',.8,1.35,3,.3,13,TEAL,True)
for i,(t,b,c) in enumerate([('Python','Programming language',TEAL),('Scikit-learn','Dataset / MLP',PURPLE),('Streamlit','Interactive interface',TEAL),('NumPy','Numerical operations',PURPLE)]): card(s,t,b,.8+(i%2)*2.7,1.85+(i//2)*1.35,2.35,1.05,c)
card(s,'METHODOLOGY','1. Load the handwritten digit dataset\n2. Normalize and prepare image data\n3. Train the ANN model\n4. Test using unseen data\n5. Connect model to Streamlit\n6. Display predicted digit',6.25,1.45,5.9,3.55,PURPLE)
box(s,.8,5.35,11.35,.9,CARD,TEAL); text(s,'DATASET USED IN CURRENT TRAINING',1.05,5.5,3.1,.25,11,TEAL,True); text(s,'Scikit-learn Digits Dataset   •   8 × 8 images   •   64 features   •   10 classes (0–9)',4.1,5.48,7.5,.35,15,WHITE,True)

# 6
s=base('Implementation & Working Model',6); box(s,.8,1.45,7.65,4.85,CARD,TEAL); text(s,'SCREENSHOT AREA — INSERT GENUINE APP SCREENSHOT',1.1,3.15,7.05,.5,18,TEAL,True,PP_ALIGN.CENTER); text(s,'Capture from: streamlit run app.py\nShow dashboard, uploaded digit and prediction result.',1.35,3.85,6.55,.65,14,MUTED,False,PP_ALIGN.CENTER)
card(s,'APPLICATION FEATURES','• Upload one digit image\n• ANN-based classification\n• Predicted digit + ten probabilities\n• Preprocessed image preview\n• Accuracy and confusion matrix',8.85,1.45,3.65,2.25,TEAL)
card(s,'TRAINING → TESTING','Training learns patterns and adjusts weights.\n\nTesting evaluates performance on unseen data.',8.85,4.0,3.65,2.3,PURPLE)

# 7
s=base('Results & Performance',7); text(s,'MODEL TEST ACCURACY',.85,1.5,3.5,.3,13,TEAL,True); text(s,f'{ACC}',.8,1.9,4.5,1.0,42,TEAL,True); text(s,'Accuracy achieved on the current held-out test split',.85,3.0,4,.55,14,MUTED); card(s,'CURRENT RUN','10 classes\n8×8 input image\n360 test samples\n1437 training samples',.8,4.15,3.9,1.65,PURPLE)
card(s,'OBSERVATIONS','The model learned useful digit patterns. Different writing styles and unclear strokes can cause errors. Small-resolution images may lose fine details.',5.15,1.55,3.45,2.2,TEAL); card(s,'LIMITATIONS','Fallback dataset is small and 8×8. Training stopped at the configured 10 iterations; convergence can improve with more iterations and tuning.',8.85,1.55,3.65,2.2,AMBER)
box(s,5.15,4.15,7.35,1.65,CARD,TEAL); text(s,'EVALUATION EVIDENCE',5.4,4.4,2.5,.25,12,TEAL,True); text(s,'Insert genuine confusion-matrix screenshot or image from outputs/confusion_matrix.png',5.4,4.82,6.55,.45,15,WHITE,True); text(s,'Generated from held-out test predictions — not fabricated.',5.4,5.38,6.4,.25,12,MUTED)

# 8
s=base('Conclusion, Learning Outcomes & References',8); card(s,'CONCLUSION','This project demonstrates how an ANN learns from handwritten digit images and classifies them into categories 0–9. The workflow covers dataset preparation, training, testing and interactive prediction.',.8,1.45,5.2,2.5,TEAL); card(s,'LEARNING OUTCOMES','✓ ANN fundamentals\n✓ Numerical image representation\n✓ Model training and testing\n✓ Accuracy-based evaluation\n✓ ML model with user interface',6.3,1.45,5.8,2.5,PURPLE); card(s,'FUTURE IMPROVEMENTS','Larger and more diverse dataset • improved preprocessing • more training iterations • CNN exploration',.8,4.35,5.2,1.25,AMBER); card(s,'REFERENCES','Scikit-learn documentation — Digits dataset and MLPClassifier\nPython documentation • Streamlit documentation • ANN course notes',6.3,4.35,5.8,1.25,TEAL)

# 9
s=base('Individual Contribution & Demonstration',9); card(s,'INDIVIDUAL CONTRIBUTION','Dhruv Gosavi — AD3162\n\nStudied the problem statement and ANN fundamentals.\nImplemented and executed the project.\nTested the model and observed performance.\nPrepared the interface and presentation.\nPrepared for the live demonstration.',.8,1.45,6.0,4.7,TEAL); card(s,'LIVE DEMONSTRATION','1. Open the application\n2. Upload a digit image\n3. Run the prediction\n4. Show digit and probabilities\n5. Explain the ANN workflow',7.25,1.45,5.25,3.1,PURPLE); text(s,'THANK YOU',7.35,5.2,4.9,.55,28,TEAL,True,PP_ALIGN.CENTER); text(s,'Questions?',7.35,5.75,4.9,.4,18,WHITE,False,PP_ALIGN.CENTER)

prs.save(OUT)
print(OUT)
