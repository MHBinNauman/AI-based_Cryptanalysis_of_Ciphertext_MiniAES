"""
MiniAES Bruteforce Application
Flask web application for MiniAES encryption/decryption with ML-powered bruteforce attack.
"""

import os
import warnings
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from utils import MiniAES, MLEnglishClassifierSVM, load_model

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning)

# ============================================================
# FLASK APP CONFIGURATION
# ============================================================
app = Flask(__name__)
CORS(app)

# Model path configuration
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'english_classifier_svm.pkl')

# ============================================================
# LOAD THE TRAINED SVM MODEL
# ============================================================
model_package = load_model(MODEL_PATH)

if model_package is not None:
    try:
        # Extract components from the model package
        calibrated_svm = model_package['model']
        vectorizer = model_package['vectorizer']
        scaler = model_package['scaler']
        extractor = model_package['extractor']

        print("[OK] Model loaded successfully!")
        print(f"     Model type: {type(calibrated_svm)}")
        print(f"     Features: {scaler.n_features_in_}")
        print("=" * 60)

    except Exception as e:
        print(f"[X] Error extracting model components: {e}")
        print("\nYour pickle file might have different structure")
        print("   Expected keys: 'model', 'vectorizer', 'scaler', 'extractor'")
        if isinstance(model_package, dict):
            print(f"   Found keys: {list(model_package.keys())}")
        calibrated_svm = None
        vectorizer = None
        scaler = None
        extractor = None
else:
    print("[!] Model will be None - bruteforce will not work!")
    calibrated_svm = None
    vectorizer = None
    scaler = None
    extractor = None


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route('/')
def home():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/encrypt', methods=['POST'])
def encrypt():
    """
    Encrypt plaintext with MiniAES.

    Request JSON:
        - plaintext (str): Text to encrypt
        - key (str): 16-bit binary key

    Returns:
        JSON with ciphertext (Base64) and key info
    """
    try:
        data = request.get_json()
        plaintext = data.get('plaintext', '')
        key_binary = data.get('key', '')

        if not plaintext:
            return jsonify({'error': 'No plaintext provided'}), 400

        if len(key_binary) != 16 or not all(c in '01' for c in key_binary):
            return jsonify({'error': 'Invalid key format'}), 400

        # Convert binary key to integer
        key = int(key_binary, 2)

        # Create MiniAES instance and encrypt
        aes = MiniAES(key)
        ciphertext_base64 = aes.encrypt_string(plaintext)

        return jsonify({
            'success': True,
            'ciphertext': ciphertext_base64,
            'key': key,
            'key_hex': f'{key:04x}',
            'key_binary': key_binary
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/bruteforce', methods=['POST'])
def bruteforce():
    """
    Bruteforce decrypt ciphertext using ML model.

    Request JSON:
        - ciphertext (str): Base64-encoded ciphertext

    Returns:
        JSON with top 7 most likely decryptions ranked by ML score
    """
    try:
        data = request.get_json()
        ciphertext_base64 = data.get('ciphertext', '').strip()

        if not ciphertext_base64:
            return jsonify({'error': 'No ciphertext provided'}), 400

        if calibrated_svm is None:
            return jsonify({'error': 'Model not loaded'}), 500

        # Initialize ML classifier
        ml_classifier = MLEnglishClassifierSVM(
            calibrated_svm, vectorizer, extractor, scaler
        )

        # Try all 65536 keys
        results = []

        for key in range(65536):
            try:
                # Create MiniAES instance and decrypt
                aes = MiniAES(key)
                plaintext = aes.decrypt_string(ciphertext_base64)

                # Skip if not valid ASCII
                if not all(32 <= ord(c) <= 126 or c in '\n\r\t' for c in plaintext):
                    continue

                # Get ML score
                score = ml_classifier.predict_probability(plaintext)

                results.append({
                    'key': key,
                    'key_hex': f'{key:04x}',
                    'key_binary': f'{key:016b}',
                    'plaintext': plaintext,
                    'score': score
                })

            except Exception:
                # Skip keys that cause errors (invalid UTF-8, padding issues, etc.)
                continue

        # Sort by score and get top 7
        results.sort(key=lambda x: x['score'], reverse=True)
        top_results = results[:7]

        return jsonify({
            'success': True,
            'total_keys_tested': 65536,
            'valid_results': len(results),
            'top_results': top_results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/decrypt', methods=['POST'])
def decrypt():
    """
    Decrypt with a specific key.

    Request JSON:
        - ciphertext (str): Base64-encoded ciphertext
        - key (str): 16-bit binary key

    Returns:
        JSON with decrypted plaintext and key info
    """
    try:
        data = request.get_json()
        ciphertext_base64 = data.get('ciphertext', '').strip()
        key_binary = data.get('key', '')

        if not ciphertext_base64:
            return jsonify({'error': 'No ciphertext provided'}), 400

        if len(key_binary) != 16 or not all(c in '01' for c in key_binary):
            return jsonify({'error': 'Invalid key format'}), 400

        # Convert binary key to integer
        key = int(key_binary, 2)

        # Create MiniAES instance and decrypt
        aes = MiniAES(key)
        plaintext = aes.decrypt_string(ciphertext_base64)

        return jsonify({
            'success': True,
            'plaintext': plaintext,
            'key': key,
            'key_hex': f'{key:04x}',
            'key_binary': key_binary
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'running',
        'model_loaded': calibrated_svm is not None
    })


# ============================================================
# MAIN ENTRY POINT
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("[*] Starting MiniAES Bruteforce Server...")
    print("=" * 60)
    print("[>] Access the app at: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)

