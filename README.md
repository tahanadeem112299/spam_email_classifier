# Email Spam Classifier (Streamlit App)

A Streamlit web application for classifying emails as **Spam** or **Not Spam (Ham)** using a pre-trained scikit-learn pipeline or model saved in `spam_classifier.pkl`.

## Project Structure

```text
.
├── frontned.py          # Streamlit frontend app (note: original filename typo)
├── spam_classifier.pkl  # Saved model / pipeline (placed in the same folder)
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```

## Setup & Installation

1. Make sure `frontned.py` and `spam_classifier.pkl` are in the same directory.
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run frontned.py
```

## Usage

1. Open the local URL shown in the terminal (usually `http://localhost:8501`).
2. Select a quick test sample or paste your own email text into **Email Content**.
3. Click **Classify Email** to view the prediction (`SPAM EMAIL` or `NOT SPAM (HAM)`) and confidence score (when `predict_proba` is supported).

## Troubleshooting & Notes

- **Model loading:** The app loads `spam_classifier.pkl` relative to `frontned.py` using `joblib.load` with a `pickle.load` fallback.
- **Version mismatch:** Keep the Python, `scikit-learn`, and `joblib` versions close to the environment used during training to avoid unpickling errors.
- **Phishing / False Negatives:** Models trained mainly on short SMS spam datasets may miss phishing emails with account-suspension alerts or URLs. Improving training data (e.g., adding email/phishing datasets), using n-grams in TF-IDF, keeping consistent text preprocessing, or tuning the probability threshold can help.
