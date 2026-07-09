# BananaGuard AI 🍌

A production-ready AI web application for Banana Leaf Disease Diagnosis and Smart Farming Assistance.

## Features
- **Disease Prediction**: Detects Rhizome Root, Fusarium Wilt, Healthy, and Natural Death.
- **Deep Learning**: Uses `banana_model.h5` (TensorFlow/Keras).
- **Structured Reports**: detailed diagnosis with visual features, causes, and solutions.
- **Multi-Language**: Instant translation to Tamil, Telugu, Malayalam, Kannada, Marathi, Hindi.
- **Voice Assistant**: Reads diagnosis aloud in the selected language.
- **Smart Chatbot**: Specialized farming assistant for fertilizer, pests, and irrigation advice.

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Model Setup**:
    -   Place your trained model file `banana_model.h5` in this directory.
    -   *Note: If the model is missing, the app will run in "Demo Mode" with mock predictions.*

3.  **Run the Application**:
    ```bash
    python app.py
    ```

4.  **Access**:
    -   Open browser at `http://localhost:5000`

## Project Structure
- `app.py`: Main Flask backend with AI logic.
- `templates/index.html`: Modern, glassmorphism UI.
- `static/style.css`: Styling and animations.
- `static/script.js`: Frontend logic (AJAX, Speech API, Chatbot).
- `requirements.txt`: Python package list.

## Technologies
- **Backend**: Flask, TensorFlow 2.19.0
- **Frontend**: HTML5, Vanilla CSS, JavaScript
- **AI**: Convolutional Neural Network (CNN)
- **Speech**: Web Speech API
