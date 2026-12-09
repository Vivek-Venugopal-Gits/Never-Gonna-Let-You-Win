# ✊ Never Gonna Let You Win

**An AI-powered Rock-Paper-Scissors game that uses Computer Vision and Deep Learning to predict your next move and challenge you in real time.**

Never Gonna Let You Win is a Python-based interactive Rock-Paper-Scissors game that combines **Computer Vision, Hand Gesture Recognition, and Long Short-Term Memory (LSTM) neural networks** to create an intelligent gaming experience.

The application uses your webcam to detect and classify hand gestures into Rock, Paper, or Scissors using MediaPipe. It maintains a history of your previous moves and uses an LSTM model to predict your next gesture. Based on that prediction, the AI selects a counter-move to beat you.

The game runs locally, displays the detected gesture and AI's prediction, and keeps track of the scores between you and the AI.

---

## 1. How the Project Works

The project follows a combination of computer vision and sequence-based machine learning to make the game interactive.

Instead of relying on random AI moves throughout the game, it attempts to learn patterns in the player's gesture history and predict the next move.

### Step 1: Webcam Input

The application accesses the system webcam using OpenCV.

- Captures video frames continuously.
- Passes frames to the gesture detection module.
- Processes a gesture once every five seconds.
- Displays game information directly on the webcam feed.

### Step 2: Hand Detection and Gesture Recognition

MediaPipe Hands detects the player's hand and extracts 21 hand landmarks.

The application uses the vertical positions of selected finger landmarks to identify raised fingers.

The gesture classification logic is based on the number of raised fingers:

| Gesture | Classification | Raised Fingers |
|---|---|---|
| Rock | `0` | 0–1 |
| Paper | `1` | 4 |
| Scissors | `2` | 2–3 |

The resulting gesture is converted into a numerical representation and passed to the game logic.

### Step 3: Gesture History Collection

The application maintains a rolling history of the player's last five gestures.

Each gesture is represented numerically:

- `0` – Rock
- `1` – Paper
- `2` – Scissors

This sequence becomes the input for the LSTM prediction model.

### Step 4: Next Gesture Prediction Using LSTM

The LSTM model processes the player's recent gesture sequence and predicts the probability of the next gesture.

The model architecture consists of:

- LSTM layer with 64 units.
- Dropout layer with a rate of 0.2.
- LSTM layer with 32 units.
- Dropout layer with a rate of 0.2.
- Dense output layer with 3 neurons and softmax activation.

The model returns probabilities for Rock, Paper, and Scissors.

The gesture with the highest predicted probability is selected as the predicted next move.

**Important:** The project currently trains the LSTM model using synthetic gesture sequences generated with predefined transition probabilities. It does not yet train on real player gameplay data.

### Step 5: AI Counter-Move Selection

After predicting the player's next gesture, the AI chooses the move that defeats the predicted gesture.

The counter-move logic is:

| Predicted Player Move | AI Counter-Move |
|---|---|
| Rock | Paper |
| Paper | Scissors |
| Scissors | Rock |

The counter-move is calculated using:

`AI Move = (Predicted Gesture + 1) % 3`

### Step 6: Game Result and Score Tracking

The application compares the player's actual gesture against the AI's selected move.

The game determines whether the result is:

- User Wins
- AI Wins
- Tie

The score is updated accordingly and displayed on the webcam window.

A new round becomes available after the five-second interval.

---

## 2. System Architecture

The project is divided into four primary components:

1. **Webcam and Game Controller (`main.py`)** – Handles video capture, game execution, prediction, and score management.
2. **Gesture Recognition (`gesture_utils.py`)** – Detects hand landmarks and classifies hand gestures.
3. **LSTM Training (`train_lstm.py`)** – Generates synthetic gesture sequences, trains the neural network, and saves the model.
4. **Trained Model (`models/lstm_model.h5`)** – Stores the trained LSTM model used during gameplay.

### High-Level Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[OpenCV Frame Capture]
    B --> C[MediaPipe Hand Detection]
    C --> D[Extract 21 Hand Landmarks]
    D --> E[Gesture Classification]
    E --> F[Rock / Paper / Scissors]
    F --> G[Update Gesture History]
    G --> H[LSTM Prediction Model]
    H --> I[Predict Next Gesture]
    I --> J[AI Counter-Move Selection]
    J --> K[Compare Actual and AI Moves]
    K --> L[Calculate Game Result]
    L --> M[Update Scoreboard]
    M --> N[Display Results on Webcam]
```

### Machine Learning Training Workflow

The LSTM model is trained separately before the game starts.

```mermaid
flowchart TD
    A[Start Model Training] --> B[Generate Synthetic Gesture Sequences]
    B --> C[Create Input Sequences of Length 5]
    C --> D[Generate Next Gesture Labels]
    D --> E[One-Hot Encode Labels]
    E --> F[Split Training and Validation Data]
    F --> G[Build LSTM Architecture]
    G --> H[Train Neural Network]
    H --> I[Validate Model]
    I --> J[Save Trained Model]
    J --> K[models/lstm_model.h5]
```

### Game Round Workflow

```mermaid
flowchart TD
    A[Start Game] --> B[Capture Webcam Frame]
    B --> C{Five-Second Interval Completed?}
    C -- No --> B
    C -- Yes --> D{Hand Detected?}
    D -- No --> B
    D -- Yes --> E[Classify Gesture]
    E --> F[Append Gesture to History]
    F --> G{History Length at Least 5?}
    G -- No --> H[Select Random Prediction]
    G -- Yes --> I[LSTM Predicts Next Gesture]
    H --> J[Choose AI Counter-Move]
    I --> J
    J --> K[Compare Player and AI Moves]
    K --> L[Update Scores]
    L --> M[Display Round Results]
    M --> B
```

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Webcam access and real-time video processing |
| MediaPipe | Hand detection and landmark extraction |
| NumPy | Numerical operations and input preparation |
| TensorFlow / Keras | LSTM model development and inference |
| Scikit-learn | Training and validation dataset splitting |

### Core Concepts

- Computer Vision
- Hand Landmark Detection
- Gesture Recognition
- Deep Learning
- Long Short-Term Memory (LSTM)
- Sequential Data Prediction
- Real-Time Video Processing
- Neural Network Training and Inference

---

## 4. Project Structure

```text
never-gonna-let-you-win/
│
├── gesture_utils.py
│   └── Hand detection and gesture classification
│
├── main.py
│   └── Main game controller and AI prediction logic
│
├── train_lstm.py
│   └── Synthetic data generation and LSTM training
│
├── requirements.txt
│   └── Python dependencies
│
└── models/
    └── lstm_model.h5
        └── Trained LSTM model (generated during training)
```

**Note:** The `models/` directory and trained model file are generated when you run the training script. They are not included in the provided source directory.

---

## 5. Running the Project Locally

Follow the instructions below to set up and run the project on your local machine.

### Prerequisites

Make sure you have the following installed:

- Python 3.9–3.11 (depending on package compatibility).
- Working webcam.
- Git.
- pip package manager.

A dedicated Python virtual environment is recommended.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Vivek-Venugopal-Gits/never-gonna-let-you-win.git
```

Navigate into the project directory:

```bash
cd never-gonna-let-you-win
```

### Step 2: Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If the requirements file is empty or dependencies are not listed, install them manually:

```bash
pip install opencv-python mediapipe numpy tensorflow scikit-learn
```

### Step 4: Train the LSTM Model

Before starting the game, generate the trained LSTM model.

Create the models directory:

```bash
mkdir models
```

Run the training script:

```bash
python train_lstm.py
```

The training script will:

1. Generate 5,000 synthetic gesture sequences.
2. Prepare training and validation datasets.
3. Build the LSTM neural network.
4. Train the model for 20 epochs.
5. Save the trained model as:

```text
models/lstm_model.h5
```

Once training completes, the model is ready for gameplay.

**Note:** You only need to train the model once unless you want to retrain it or modify the training configuration.

### Step 5: Start the Game

Run the main application:

```bash
python main.py
```

The application will:

1. Initialize the webcam.
2. Detect your hand using MediaPipe.
3. Classify your gesture.
4. Maintain the last five detected gestures.
5. Predict your next gesture using the LSTM model.
6. Select an AI counter-move.
7. Display the result and scoreboard.

### Step 6: Play the Game

- Position your hand clearly in front of the webcam.
- Show Rock, Paper, or Scissors.
- The application processes your gesture at five-second intervals.
- View the AI prediction and counter-move on the screen.
- Check the scoreboard to see who is winning.

Press **`q`** to exit the game.

---

## 6. Model Architecture

The project uses a sequential LSTM architecture to process gesture sequences.

### Input

The model accepts five consecutive gesture values:

```text
Input Shape: (1, 5, 1)
```

### Architecture

```text
Input Sequence
     |
     v
LSTM Layer (64 Units)
     |
     v
Dropout (0.2)
     |
     v
LSTM Layer (32 Units)
     |
     v
Dropout (0.2)
     |
     v
Dense Layer (3 Units)
     |
     v
Softmax Activation
     |
     v
Predicted Gesture
```

### Training Configuration

| Parameter | Value |
|---|---|
| Training Samples | 5,000 |
| Sequence Length | 5 |
| Number of Classes | 3 |
| Training / Validation Split | 80% / 20% |
| Epochs | 20 |
| Batch Size | 16 |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |

The training data is generated using predefined transition probabilities between Rock, Paper, and Scissors.

---

## 7. Current Implementation and Limitations

The project demonstrates the integration of computer vision and sequence-based deep learning, but there are some limitations in its current implementation.

- **Synthetic Training Data:** The LSTM is trained using generated gesture sequences rather than real gameplay histories.
- **Gesture Classification:** Hand gestures are classified using a landmark-based heuristic rather than a separately trained gesture classification model.
- **Prediction Warm-up:** Until five gestures are collected, the application selects a random predicted gesture.
- **Prediction Strategy:** The AI counters the predicted gesture, but this does not guarantee a win because the actual player gesture may differ from the prediction.
- **Hand Orientation:** Gesture classification relies on vertical landmark positions and may be affected by hand orientation, camera angle, or unusual hand positions.
- **Single-Hand Detection:** The application processes only one hand.
- **Fixed Interval:** Gesture processing is configured for a five-second interval.

These are potential areas for further development.

---

## 8. Future Improvements

Potential improvements to make the project more intelligent and robust:

- Train the LSTM using actual player gameplay data.
- Improve gesture classification using more comprehensive landmark analysis.
- Add confidence thresholds for gesture recognition.
- Introduce a graphical user interface.
- Implement difficulty levels based on prediction accuracy.
- Store gameplay history and player statistics.
- Add support for multiple players.
- Improve prediction using longer gesture sequences and player-specific patterns.
- Evaluate model performance using real-world gameplay data.

---

## 9. Learning Outcomes

This project explores the practical integration of multiple AI and software development concepts:

- Implementing real-time hand detection using MediaPipe.
- Extracting and interpreting hand landmarks.
- Building heuristic-based gesture recognition systems.
- Preparing sequential datasets for machine learning.
- Designing and training LSTM neural networks using TensorFlow/Keras.
- Integrating trained machine learning models into Python applications.
- Processing real-time webcam input using OpenCV.
- Building an interactive application that combines computer vision and deep learning.

---

## 10. Author

**Vivek Venugopal**

Computer Science and Engineering Graduate | Python Developer | AI/ML Enthusiast

- GitHub: [Vivek-Venugopal-Gits](https://github.com/Vivek-Venugopal-Gits)
- LinkedIn: [Vivek Venugopal](https://linkedin.com/in/vivek-venugopal-dev/)

---

**Never Gonna Let You Win — Because the AI is always one move ahead!** ✊✋✌️
