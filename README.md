# Hand-Sign Letter Recognition

A computer-vision project for recognizing **24 static hand-sign letters** from images and webcam input. The project combines an image-based deep-learning model with a hand-landmark model and provides Streamlit, sign-to-text, and custom phrase demonstrations.

> **Scope:** This project recognizes static hand-sign letter shapes. The supported classes are `A–Y` excluding `J` and `Z`, because J and Z require motion. The phrase demo is a custom demonstration and is **not** a complete Indian Sign Language word/phrase translator.

---

## 1. Project Overview

The system uses two complementary recognition approaches:

1. **EfficientNet-B0 transfer learning**
   - Main image-based classifier.
   - Uses the complete image as input.
   - Produces the top-5 letter predictions and confidence scores.

2. **MediaPipe hand landmarks + SVM**
   - Detects hand landmarks.
   - Converts the landmarks into normalized geometric features.
   - Uses an SVM classifier as a second opinion.
   - Does not rely directly on image colour or background.

The application compares the two predictions and warns the user when confidence is low or when the models disagree.

---

## 2. Supported Classes

The trained classifier contains 24 static letter classes:

```text
A B C D E F G H I K L M N O P Q R S T U V W X Y
```

`J` and `Z` are not included because their signs require movement.

---

## 3. Main Features

- Static hand-sign letter recognition.
- EfficientNet-B0 transfer-learning classifier.
- MediaPipe hand-landmark detection.
- SVM-based keypoint classifier.
- Top-5 prediction probabilities.
- Confidence-based warnings.
- Model-agreement checking.
- Hand-keypoint visualization.
- Streamlit image/webcam interface.
- Real-time sign-to-text demonstration.
- Custom gesture-to-phrase demonstration.
- Optional text-to-speech.
- Optional CLIP zero-shot gesture-naming experiment.
- Robustness evaluation under image transformations.

---

## 4. System Architecture

```text
                    Input
              Image / Webcam
                     |
                     v
             Image Preprocessing
                     |
          +----------+----------+
          |                     |
          v                     v
   EfficientNet-B0        MediaPipe Hand
   Image Classifier          Landmarks
          |                     |
          v                     v
   Letter + Confidence      Normalized
                             Keypoints
                                |
                                v
                           SVM Classifier
                                |
                                v
                     Keypoint Letter Prediction
                                |
                 +--------------+--------------+
                 |                             |
                 v                             v
          Compare Results              Confidence Check
                 |                             |
                 +--------------+--------------+
                                |
                                v
                  Final Application Output
```

---

## 5. Dataset

The project uses a dataset containing: 
Dataset linl: https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1000-IndiSignLang.zip

- **4,972 JPEG images**
- **24 classes**
- Approximately **116–259 images per class**
- One folder per letter
- `J` and `Z` are absent because they involve motion

The dataset is included in the repository under `Indian Sign Languag recognition/Dataset/`. It contains **4,972 JPEG images across 24 class folders**. The class counts range from 116 to 259 images.

The documented group-aware split contains:

| Split | Images |
|---|---:|
| Training | 3,483 |
| Validation | 749 |
| Test | 740 |
| **Total** | **4,972** |

The split was designed to reduce leakage from near-identical images. The project also performs near-duplicate analysis and robustness testing before the final evaluation.

---

## 6. Data Processing and Training Workflow

The notebook follows this general workflow:

1. Inspect the dataset and class distribution.
2. Check image dimensions and corrupt files.
3. Analyze near-duplicate images.
4. Create a group-aware, approximately class-balanced train/validation/test split.
5. Resize the complete image to a square representation.
6. Apply ImageNet normalization.
7. Apply training augmentation such as:
   - Random crop
   - Rotation
   - Colour jitter
   - Blur
   - Random down/up resizing
8. Avoid horizontal flipping because mirroring can change the interpretation of a sign.
9. Train and evaluate the image classifier.
10. Extract MediaPipe hand landmarks.
11. Normalize landmark coordinates relative to the wrist and hand scale.
12. Train the keypoint SVM.
13. Evaluate the models on the held-out test set.
14. Run robustness experiments.

---

## 7. Models

### 7.1 EfficientNet-B0

The primary model is **EfficientNet-B0** using transfer learning.

The inference implementation:

- Loads `outputs/effnet_b0.pt`.
- Uses 24 output classes.
- Resizes the complete image to `224 × 224` for the network.
- Uses ImageNet mean/std normalization.
- Returns the top-5 predictions.

This is the main model used by the Streamlit application.

### 7.2 MediaPipe + SVM

The second recognition path uses:

```text
Image
  ↓
MediaPipe Hand Landmarker
  ↓
21 hand landmarks
  ↓
Wrist-relative coordinates
  ↓
Scale normalization
  ↓
SVM classifier
  ↓
Letter prediction
```

The implementation uses the saved:

```text
outputs/keypoint_model.joblib
outputs/hand_landmarker.task
```

The detector also retries with different confidence levels and larger canvases when necessary.

---

## 8. Reported Model Results

The project documentation reports the following results on the **740-image held-out test set**:

| Model | Errors | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| **EfficientNet-B0** | **0** | **100.0%** | **1.000** |
| Baseline CNN | 0 | 100.0% | 1.000 |
| Keypoint SVM | 10 | 98.6% | 0.988 |
| Hybrid | 9 | 98.8% | 0.988 |

The documented result for EfficientNet-B0 is therefore **100.0% accuracy on the reported held-out test set**.

The project does not use the hybrid model as the main model because the reported hybrid result is lower than the EfficientNet-B0 result.

---

## 9. Robustness Evaluation

The project also evaluates performance after transformations that were not used directly as training targets.

| Validation condition | Baseline CNN | EfficientNet-B0 |
|---|---:|---:|
| Original | 99.7% | **100.0%** |
| Grayscale | 4.9% | **99.7%** |
| Colour channels swapped | 8.8% | **99.9%** |
| Darker ×0.6 | 97.1% | **99.9%** |
| Brighter ×1.4 | 99.7% | **99.9%** |
| Strong blur | 73.7% | **83.0%** |
| Centre hidden | 27.9% | **40.9%** |
| Edges hidden | 86.9% | **99.5%** |

These experiments show that the EfficientNet model is substantially more robust than the baseline CNN to grayscale and colour-channel changes.

Strong blur and partially hidden information remain difficult conditions.

---

## 10. Hand Detection

The keypoint extraction process uses multiple detection attempts.

The documented validation result is:

- **99.4% hand-detection success** with retries.

The retry process changes the detector confidence and, when required, places the image on a larger gray canvas to help the hand detector.

---

## 11. Streamlit Application

The main user interface is implemented in:

```text
app.py
```

Run it with:

```bash
streamlit run app.py
```

The application supports:

- Uploading JPG/JPEG/PNG/WEBP images.
- Taking a photo using the webcam through Streamlit.
- Displaying the input image.
- Displaying detected hand keypoints.
- Showing the predicted letter.
- Showing EfficientNet confidence.
- Showing top-5 probabilities.
- Showing the keypoint-model prediction.
- Reporting model agreement/disagreement.
- Warning when confidence is below 70%.

### Recommended input

For better results:

- Use one hand.
- Keep the complete hand inside the frame.
- Use reasonably even lighting.
- Prefer a simple background.
- Do not mirror or flip the image.
- Hold the hand sign clearly.

---

## 12. Sign-to-Text

The real-time sign-to-text demonstration is implemented in:

```text
sign_to_text.py
```

Run:

```bash
python sign_to_text.py
```

The program reads webcam frames and adds a letter after the same confident prediction has been held for approximately one second.

### Recognition modes

**STRICT mode**

```text
EfficientNet confidence >= 80%
AND
keypoint model agrees with the EfficientNet prediction
```

**RELAXED mode**

```text
EfficientNet confidence >= 60%
```

Strict mode is intended to reduce incorrect letters, while relaxed mode makes typing easier.

### Keyboard controls

| Key | Action |
|---|---|
| `SPACE` | Add a space |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the text |
| `S` | Speak the text |
| `M` | Switch STRICT/RELAXED mode |
| `ESC` | Quit |

Speech is optional and uses `pyttsx3` if installed.

---

## 13. Custom Sign-to-Phrase Demo

The file:

```text
sign_to_phrase.py
```

provides a small custom phrase demonstration.

The current mappings implemented in the code are:

| Letter shape | Displayed phrase |
|---|---|
| `B` | Hello |
| `V` | Hi |
| `O` | OK |
| `X` | Not OK |

This module should be understood as a **custom demonstration mapping**, not as a complete ISL phrase-recognition system.

Run:

```bash
python sign_to_phrase.py
```

Controls:

| Key | Action |
|---|---|
| `M` | Switch STRICT/RELAXED mode |
| `V` | Toggle voice |
| `ESC` | Quit |

---

## 14. Optional CLIP Gesture-Naming Experiment

The file:

```text
step12_gesture_names_cell.py
```

contains an optional experiment using:

```text
openai/clip-vit-base-patch32
```

The experiment uses CLIP zero-shot classification to assign general visual gesture names such as:

```text
OK
Thumbs up
Not OK
Hello
Stop
Peace
Fist
Pointing
Call me
Rock on
Crossed
One
Three
Four
Five
Pinch
Flat hand
Claw
```

It evaluates up to 60 randomly selected training images per letter and uses two text-prompt templates.

The experiment writes:

```text
letter_gesture_names.csv
gesture_names.json
```

This experiment is **not an ISL translation model**. It is a separate visual-language experiment for assigning general gesture descriptions to the learned letter shapes.

---

## 15. Project Structure

The repository should follow this structure:

```text
project-root/
│
├── app.py
├── sign_model.py
├── sign_to_text.py
├── sign_to_phrase.py
├── step12_gesture_names_cell.py
├── Indian_Sign_Language_Recognition.ipynb
├── requirements.txt
├── README.md
│
├── outputs/
│   ├── effnet_b0.pt
│   ├── keypoint_model.joblib
│   └── hand_landmarker.task
│
├── images/
│   ├── test_confusion_matrix.png
│   └── keypoint_samples.png
│
└── Dataset/
    └── <24 letter folders>
```

The dataset is included in the repository. The exact generated artifacts inside `outputs/` depend on running the training notebook.

---

## 16. Installation

### Step 1 — Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### Step 2 — Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install PyTorch

Install the appropriate PyTorch build for your machine from the official PyTorch installation instructions.

For GPU training, select the CUDA build compatible with your system.

### Step 4 — Install project dependencies

```bash
pip install -r requirements.txt
```

For optional text-to-speech:

```bash
pip install pyttsx3
```

---

## 17. Requirements

The project requirements include:

```text
torch==2.9.1
torchvision==0.24.1
numpy==2.2.6
pandas==2.3.3
matplotlib==3.10.8
scikit-learn==1.8.0
pillow==12.0.0
tqdm==4.67.1
seaborn==0.13.2
mediapipe==1.2.3
joblib
scipy
streamlit
opencv-contrib-python
ipykernel
```

PyTorch should be installed according to the hardware-specific instructions for the target machine.

---

## 18. Running the Notebook

The complete training and analysis workflow is stored in:

```text
Indian_Sign_Language_Recognition.ipynb
```

Open the notebook and run the cells in order.

The notebook is responsible for the project workflow including dataset inspection, preprocessing, splitting, feature/model preparation, training, evaluation, and analysis.

Saved model artifacts are then used by `sign_model.py` and the application scripts.

---

## 19. Limitations

### Same-session evaluation

The documented training, validation, and test images share the same general capture conditions, including people, backgrounds, and cameras.

Therefore, the reported test accuracy should **not** be interpreted as guaranteed performance on completely new people, cameras, or environments.

### Near-duplicates

Near-duplicate analysis reduces leakage, but near-identical images are not completely eliminated from the overall dataset relationship.

### Closed-set classifier

The classifier is trained to choose one of the 24 known letter classes. It does not have a dedicated "no sign" or "unknown sign" class.

Therefore, an image outside the supported classes may still receive a letter prediction unless confidence/agreement checks identify it as uncertain.

### Static signs only

J and Z require motion and are not included in this static-image classifier.

### Robustness limitations

Strong blur and partial occlusion remain difficult conditions.

### Not a complete communication system

This is a computer-vision learning project and should not be treated as a production assistive-communication system or a complete ISL translator.

---

## 20. Future Improvements

Possible future improvements include:

- Collecting data from more people.
- Testing with completely new cameras and environments.
- Adding a dedicated "no sign" class.
- Adding temporal models for motion-based J and Z.
- Building a true sequence-based sign-to-word/phrase system.
- Improving calibration of prediction confidence.
- Expanding the dataset with more lighting, backgrounds, skin tones, hand orientations, and camera conditions.
- Adding an external test set that is completely independent of the training sessions.
- Deploying the model as a web or mobile application.

---

## 21. Key Takeaways

The project demonstrates that:

- EfficientNet-B0 provides the strongest reported image-classification performance.
- MediaPipe + SVM provides an independent hand-geometry-based second opinion.
- Model agreement can be useful for confidence checking.
- Robustness testing reveals weaknesses that a single accuracy number cannot show.
- The current system is designed for **static hand-sign letter recognition**, not full continuous sign-language translation.

---

## 22. Acknowledgements

- Dataset supplied with the course project brief.
- **MediaPipe** for hand-landmark detection.
- **Torchvision** for the EfficientNet-B0 architecture and pretrained-model ecosystem.
- **Streamlit** for the interactive application interface.
- **CLIP** for the optional zero-shot gesture-naming experiment.

---

## 23. License / Dataset Notice

Add the project's intended software license here before publishing the repository.

The dataset is included in this repository. Follow the dataset provider/course terms when using or redistributing it.
