# MiniAES Bruteforce Attack with ML-Powered Decryption

A Flask web application demonstrating an AI-powered bruteforce attack on the MiniAES cipher. This project uses a trained Support Vector Machine (SVM) model to identify valid English plaintext from decryption attempts, making it significantly more effective than traditional bruteforce approaches.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [How It Works](#how-it-works)
- [Technologies Used](#technologies-used)
- [License](#license)

## Overview

MiniAES is a simplified 16-bit block cipher based on the AES structure, designed for educational purposes. This application demonstrates how machine learning can be leveraged in cryptanalysis by using a trained SVM classifier to distinguish between valid English text and random character sequences during a bruteforce attack.

## Features

- **MiniAES Encryption/Decryption**: Full implementation of the MiniAES cipher
- **ML-Powered Bruteforce**: Intelligent key search using SVM classification
- **Web Interface**: User-friendly browser-based interface
- **REST API**: JSON-based API for programmatic access
- **Real-time Results**: Top 7 most likely decryptions ranked by confidence score

## Project Structure

```
final_app/
├── app.py                    # Main Flask application
├── check_model.py            # Model compatibility checker utility
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── models/
│   └── english_classifier_svm.pkl  # Trained SVM model
├── static/
│   ├── css/                  # Stylesheets
│   └── js/                   # JavaScript files
├── templates/
│   └── index.html            # Main web interface
└── utils/
    ├── __init__.py           # Package exports
    ├── mini_aes.py           # MiniAES cipher implementation
    ├── feature_extractor.py  # Text feature extraction
    ├── ml_classifier.py      # ML classifier wrapper
    └── model_loader.py       # Model loading utilities
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Setup

1. **Clone or download the repository**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify model compatibility** (optional)
   ```bash
   python check_model.py
   ```

## Usage

### Starting the Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Using the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. **To Encrypt**: Enter plaintext and a 16-bit binary key, then click "Encrypt"
3. **To Bruteforce**: Paste the Base64 ciphertext and click "Bruteforce Attack"
4. View the top 7 most likely decryptions ranked by ML confidence score

### Using Flask CLI

Alternatively, you can use the Flask development server:

```bash
flask run
```

## API Endpoints

### `GET /`
Serves the main web interface.

### `POST /encrypt`
Encrypts plaintext using MiniAES.

**Request Body:**
```json
{
    "plaintext": "Hello World",
    "key": "1010101010101010"
}
```

**Response:**
```json
{
    "success": true,
    "ciphertext": "Base64EncodedCiphertext==",
    "key": 43690,
    "key_hex": "aaaa",
    "key_binary": "1010101010101010"
}
```

### `POST /bruteforce`
Performs ML-powered bruteforce attack.

**Request Body:**
```json
{
    "ciphertext": "Base64EncodedCiphertext=="
}
```

**Response:**
```json
{
    "success": true,
    "total_keys_tested": 65536,
    "valid_results": 1234,
    "top_results": [
        {
            "key": 43690,
            "key_hex": "aaaa",
            "key_binary": "1010101010101010",
            "plaintext": "Hello World",
            "score": 0.95
        }
    ]
}
```

### `POST /decrypt`
Decrypts ciphertext with a specific key.

**Request Body:**
```json
{
    "ciphertext": "Base64EncodedCiphertext==",
    "key": "1010101010101010"
}
```

### `GET /health`
Health check endpoint.

**Response:**
```json
{
    "status": "running",
    "model_loaded": true
}
```

## How It Works

### MiniAES Cipher
MiniAES is a 16-bit block cipher that follows the AES structure with:
- 16-bit block size
- 16-bit key
- 2 rounds of encryption
- S-box substitution, ShiftRows, MixColumns, and AddRoundKey operations

### ML Classification
The SVM classifier uses a combination of features:
1. **TF-IDF Features**: Text vectorization using character n-grams
2. **Statistical Features**: 25 hand-crafted features including:
   - Character type ratios (uppercase, lowercase, digits, etc.)
   - Word-level statistics (count, length distribution)
   - Entropy and character diversity
   - Common English word patterns

### Bruteforce Attack
1. Iterate through all 65,536 possible keys (2^16)
2. Decrypt the ciphertext with each key
3. Filter out non-printable ASCII results
4. Score each decryption using the ML model
5. Return the top 7 results ranked by confidence

## Technologies Used

- **Flask**: Web framework
- **scikit-learn**: Machine learning (SVM classifier)
- **NumPy**: Numerical computations
- **Flask-CORS**: Cross-Origin Resource Sharing support

## Troubleshooting

### Model Loading Issues
If you encounter model loading errors, run:
```bash
python check_model.py
```

This utility will diagnose and attempt to fix compatibility issues.

### Common Issues
- **"Model not loaded"**: Ensure `english_classifier_svm.pkl` is in the `models/` folder
- **Import errors**: Make sure all dependencies are installed with `pip install -r requirements.txt`

## License

This project is for educational purposes. Feel free to use and modify for learning about cryptography and machine learning.

---

**Note**: MiniAES is intentionally weak and designed for educational purposes only. Do not use it for actual encryption needs.
