from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
from flask_cors import CORS
import base64
import re
from collections import Counter
import math
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__)
CORS(app)

# ============================================================
# FEATURE EXTRACTOR CLASS (Required for unpickling the model)
# ============================================================
class TextFeatureExtractor:
    """Feature extractor for text analysis - matches training notebook"""
    
    def extract_features(self, text):
        """Extract 25 statistical features from text"""
        if not text or len(text) == 0:
            return [0] * 25
        
        features = []
        
        # Basic stats
        features.append(len(text))  # Text length
        words = text.split()
        features.append(len(words))  # Word count
        features.append(len(text) / max(len(words), 1))  # Avg word length
        
        # Character type ratios
        features.append(sum(c.isupper() for c in text) / len(text))  # Uppercase ratio
        features.append(sum(c.islower() for c in text) / len(text))  # Lowercase ratio
        features.append(sum(c.isdigit() for c in text) / len(text))  # Digit ratio
        features.append(sum(c.isspace() for c in text) / len(text))  # Space ratio
        features.append(sum(c.isalpha() for c in text) / len(text))  # Alpha ratio
        
        # Special characters
        features.append(sum(c in '.,!?;:' for c in text) / len(text))  # Punctuation
        features.append(sum(c in '()[]{}' for c in text) / len(text))  # Brackets
        
        # Vowel/consonant ratio
        vowels = 'aeiouAEIOU'
        alpha_count = sum(c.isalpha() for c in text)
        features.append(sum(c in vowels for c in text) / max(alpha_count, 1))
        
        # Word-level features
        if words:
            features.append(sum(len(w) for w in words) / len(words))  # Avg word length
            features.append(max(len(w) for w in words))  # Max word length
            features.append(min(len(w) for w in words))  # Min word length
        else:
            features.extend([0, 0, 0])
        
        # Entropy (character diversity)
        char_counts = Counter(text.lower())
        total = len(text)
        entropy = -sum((count/total) * math.log2(count/total) for count in char_counts.values() if count > 0)
        features.append(entropy)
        
        # Common English patterns
        text_lower = ' ' + text.lower() + ' '
        features.append(text_lower.count(' the ') / max(len(words), 1))
        features.append(text_lower.count(' and ') / max(len(words), 1))
        features.append(text_lower.count(' of ') / max(len(words), 1))
        features.append(text_lower.count(' a ') / max(len(words), 1))
        features.append(text_lower.count(' to ') / max(len(words), 1))
        features.append(text_lower.count(' in ') / max(len(words), 1))
        
        # Repetition patterns
        features.append(len(set(text)) / len(text))  # Character diversity
        features.append(len(set(words)) / max(len(words), 1))  # Word diversity
        
        # Pad or trim to exactly 25 features
        while len(features) < 25:
            features.append(0)
        
        return features[:25]


# ============================================================
# LOAD THE TRAINED SVM MODEL
# ============================================================
MODEL_PATH = 'english_classifier_svm.pkl'

print("\n" + "=" * 60)
print("🔍 LOADING MODEL...")
print("=" * 60)

try:
    # Try standard pickle load first
    print("Attempting standard pickle.load()...")
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f)
    print("✅ Loaded with standard pickle")
    
except Exception as e:
    print(f"⚠️  Standard load failed: {e}")
    print("Trying alternative encoding methods...")
    
    # Try with latin1 encoding (common fix for Python 2 to 3)
    try:
        print("Attempting pickle.load() with encoding='latin1'...")
        with open(MODEL_PATH, 'rb') as f:
            model_package = pickle.load(f, encoding='latin1')
        print("✅ Loaded with latin1 encoding")
    except Exception as e2:
        print(f"⚠️  Latin1 encoding failed: {e2}")
        
        # Try with bytes encoding
        try:
            print("Attempting pickle.load() with encoding='bytes'...")
            with open(MODEL_PATH, 'rb') as f:
                model_package = pickle.load(f, encoding='bytes')
            print("✅ Loaded with bytes encoding")
        except Exception as e3:
            print(f"❌ All loading methods failed!")
            print(f"\nOriginal error: {e}")
            print(f"Latin1 error: {e2}")
            print(f"Bytes error: {e3}")
            print("\n💡 Solutions:")
            print("  1. Run 'python check_model.py' to diagnose the issue")
            print("  2. Re-export the model from your Jupyter notebook")
            print("  3. Make sure the file isn't corrupted")
            model_package = None

if model_package is not None:
    try:
        # Extract components from the model package
        calibrated_svm = model_package['model']
        vectorizer = model_package['vectorizer']
        scaler = model_package['scaler']
        extractor = model_package['extractor']
        
        print("✅ Model loaded successfully!")
        print(f"   • Model type: {type(calibrated_svm)}")
        print(f"   • Features: {scaler.n_features_in_}")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Error extracting model components: {e}")
        print("\n💡 Your pickle file might have different structure")
        print("   Expected keys: 'model', 'vectorizer', 'scaler', 'extractor'")
        if isinstance(model_package, dict):
            print(f"   Found keys: {list(model_package.keys())}")
        calibrated_svm = None
        vectorizer = None
        scaler = None
        extractor = None
else:
    print("⚠️  Model will be None - bruteforce will not work!")
    calibrated_svm = None
    vectorizer = None
    scaler = None
    extractor = None


# ============================================================
# MINIAES IMPLEMENTATION (Matches original Python version)
# ============================================================
class MiniAES:
    def __init__(self, key):
        """Initialize MiniAES with a key (integer 0-65535)"""
        self.key = key & 0xFFFF  # Ensure 16-bit key
        
        self.__s_box = {
            0: '1110', 1: '0100', 2: '1101', 3: '0001',
            4: '0010', 5: '1111', 6: '1011', 7: '1000',
            8: '0011', 9: '1010', 10: '0110', 11: '1100',
            12: '0101', 13: '1001', 14: '0000', 15: '0111'
        }

        self.__inv_s_box = {
            0: '1110', 1: '0011', 2: '0100', 3: '1000',
            4: '0001', 5: '1100', 6: '1010', 7: '1111',
            8: '0111', 9: '1101', 10: '1001', 11: '0110',
            12: '1011', 13: '0010', 14: '0000', 15: '0101'
        }
        
        # Generate round keys
        self._generate_round_keys()

    def _generate_round_keys(self):
        """Generate K0, K1, and K2 from the master key"""
        self.K0 = format(self.key, '016b')
        k0_nibbles = [self.K0[i:i+4] for i in range(0, 16, 4)]

        # Generate K1
        k1_n0 = format(int(k0_nibbles[0], 2) ^ int(self.__subNibbles(int(k0_nibbles[3], 2)), 2) ^ 1, '04b')
        k1_n1 = format(int(k0_nibbles[1], 2) ^ int(k1_n0, 2), '04b')
        k1_n2 = format(int(k0_nibbles[2], 2) ^ int(k1_n1, 2), '04b')
        k1_n3 = format(int(k0_nibbles[3], 2) ^ int(k1_n2, 2), '04b')
        self.K1 = k1_n0 + k1_n1 + k1_n2 + k1_n3

        k1_nibbles = [self.K1[i:i+4] for i in range(0, 16, 4)]

        # Generate K2
        k2_n0 = format(int(k1_nibbles[0], 2) ^ int(self.__subNibbles(int(k1_nibbles[3], 2)), 2) ^ 2, '04b')
        k2_n1 = format(int(k1_nibbles[1], 2) ^ int(k2_n0, 2), '04b')
        k2_n2 = format(int(k1_nibbles[2], 2) ^ int(k2_n1, 2), '04b')
        k2_n3 = format(int(k1_nibbles[3], 2) ^ int(k2_n2, 2), '04b')
        self.K2 = k2_n0 + k2_n1 + k2_n2 + k2_n3

    def _encrypt_block(self, block_binary):
        """Encrypt a single 16-bit block"""
        ciphertext = self.__keyAddition(block_binary, self.K0)
        ciphertext = self.__Round1(ciphertext)
        ciphertext = self.__Round2(ciphertext)
        return ciphertext

    def _decrypt_block(self, block_binary):
        """Decrypt a single 16-bit block"""
        decrypted = self.__keyAddition(block_binary, self.K2)
        decrypted = self.__Round1_inv(decrypted)
        decrypted = self.__Round2_inv(decrypted)
        return decrypted

    def encrypt_string(self, plaintext):
        """Encrypt a string. Returns Base64-encoded ciphertext."""
        # Convert string to bytes
        plaintext_bytes = plaintext.encode('utf-8')
        
        # Pad to multiple of 2 bytes (16 bits)
        padding_length = (2 - len(plaintext_bytes) % 2) % 2
        plaintext_bytes += bytes([padding_length] * padding_length)
        
        # Encrypt each 16-bit block
        ciphertext_bytes = bytearray()
        for i in range(0, len(plaintext_bytes), 2):
            # Get 16-bit block
            block = int.from_bytes(plaintext_bytes[i:i+2], 'big')
            block_binary = format(block, '016b')
            
            # Encrypt block
            encrypted_binary = self._encrypt_block(block_binary)
            encrypted_int = int(encrypted_binary, 2)
            
            # Add to ciphertext
            ciphertext_bytes.extend(encrypted_int.to_bytes(2, 'big'))
        
        # Return as Base64 string
        return base64.b64encode(bytes(ciphertext_bytes)).decode('ascii')

    def decrypt_string(self, ciphertext_b64):
        """Decrypt a Base64-encoded ciphertext back to original string."""
        # Decode from Base64
        ciphertext_bytes = base64.b64decode(ciphertext_b64)
        
        # Decrypt each 16-bit block
        plaintext_bytes = bytearray()
        for i in range(0, len(ciphertext_bytes), 2):
            # Get 16-bit block
            block = int.from_bytes(ciphertext_bytes[i:i+2], 'big')
            block_binary = format(block, '016b')
            
            # Decrypt block
            decrypted_binary = self._decrypt_block(block_binary)
            decrypted_int = int(decrypted_binary, 2)
            
            # Add to plaintext
            plaintext_bytes.extend(decrypted_int.to_bytes(2, 'big'))
        
        # Remove padding
        padding_length = plaintext_bytes[-1]
        if padding_length > 0 and padding_length <= 2:
            plaintext_bytes = plaintext_bytes[:-padding_length]
        
        # Convert back to string
        return plaintext_bytes.decode('utf-8')

    # Core encryption methods
    def __keyAddition(self, input_bin, key):
        return format(int(input_bin, 2) ^ int(key, 2), '016b')

    def __subNibbles(self, inputNibble):
        return self.__s_box[inputNibble]

    def __subNibbles_inv(self, inputNibble):
        return self.__inv_s_box[inputNibble]

    def __shiftRows(self, data):
        return data[0:4] + data[12:16] + data[8:12] + data[4:8]

    def __shiftRows_inv(self, data):
        return data[0:4] + data[12:16] + data[8:12] + data[4:8]

    def __mixColumns(self, ciphertext):
        c_nibbles = [int(ciphertext[i:i + 4], 2) for i in range(0, 16, 4)]
        m = [0] * 4
        LUT2 = ['0000', '0010', '0100', '0110', '1000', '1010', '1100', '1110',
                '0011', '0001', '0111', '0101', '1011', '1001', '1111', '1101']
        LUT3 = ['0000', '0011', '0110', '0101', '1100', '1111', '1010', '1001',
                '1011', '1000', '1101', '1110', '0111', '0100', '0001', '0010']

        m[0] = int(LUT3[c_nibbles[0]], 2) ^ int(LUT2[c_nibbles[1]], 2)
        m[1] = int(LUT2[c_nibbles[0]], 2) ^ int(LUT3[c_nibbles[1]], 2)
        m[2] = int(LUT3[c_nibbles[2]], 2) ^ int(LUT2[c_nibbles[3]], 2)
        m[3] = int(LUT2[c_nibbles[2]], 2) ^ int(LUT3[c_nibbles[3]], 2)

        return ''.join(format(m[i], '04b') for i in range(4))

    def __mixColumns_inv(self, decrypted):
        d_nibbles = [int(decrypted[i:i + 4], 2) for i in range(0, 16, 4)]
        m = [0] * 4
        LUT2 = ['0000', '0010', '0100', '0110', '1000', '1010', '1100', '1110',
                '0011', '0001', '0111', '0101', '1011', '1001', '1111', '1101']
        LUT3 = ['0000', '0011', '0110', '0101', '1100', '1111', '1010', '1001',
                '1011', '1000', '1101', '1110', '0111', '0100', '0001', '0010']

        m[0] = int(LUT3[d_nibbles[0]], 2) ^ int(LUT2[d_nibbles[1]], 2)
        m[1] = int(LUT2[d_nibbles[0]], 2) ^ int(LUT3[d_nibbles[1]], 2)
        m[2] = int(LUT3[d_nibbles[2]], 2) ^ int(LUT2[d_nibbles[3]], 2)
        m[3] = int(LUT2[d_nibbles[2]], 2) ^ int(LUT3[d_nibbles[3]], 2)

        return ''.join(format(m[i], '04b') for i in range(4))

    def __Round1(self, ciphertext):
        # Nibble substitution
        nibbles = [self.__subNibbles(int(ciphertext[i:i+4], 2)) for i in range(0, 16, 4)]
        ciphertext = ''.join(nibbles)
        # Shift rows
        ciphertext = self.__shiftRows(ciphertext)
        # Mix columns
        ciphertext = self.__mixColumns(ciphertext)
        # Key addition
        ciphertext = self.__keyAddition(ciphertext, self.K1)
        return ciphertext

    def __Round2(self, ciphertext):
        # Nibble substitution
        nibbles = [self.__subNibbles(int(ciphertext[i:i+4], 2)) for i in range(0, 16, 4)]
        ciphertext = ''.join(nibbles)
        # Shift rows
        ciphertext = self.__shiftRows(ciphertext)
        # Key addition
        ciphertext = self.__keyAddition(ciphertext, self.K2)
        return ciphertext

    def __Round1_inv(self, decrypted):
        # Shift rows
        decrypted = self.__shiftRows_inv(decrypted)
        # Inverse nibble substitution
        nibbles = [self.__subNibbles_inv(int(decrypted[i:i+4], 2)) for i in range(0, 16, 4)]
        decrypted = ''.join(nibbles)
        # Key addition
        decrypted = self.__keyAddition(decrypted, self.K1)
        return decrypted

    def __Round2_inv(self, decrypted):
        # Mix columns
        decrypted = self.__mixColumns_inv(decrypted)
        # Shift rows
        decrypted = self.__shiftRows_inv(decrypted)
        # Inverse nibble substitution
        nibbles = [self.__subNibbles_inv(int(decrypted[i:i+4], 2)) for i in range(0, 16, 4)]
        decrypted = ''.join(nibbles)
        # Key addition
        decrypted = self.__keyAddition(decrypted, self.K0)
        return decrypted


# Helper functions are no longer needed - using MiniAES class methods directly


# ============================================================
# ML CLASSIFIER FOR BRUTEFORCE
# ============================================================
class MLEnglishClassifierSVM:
    """ML-based English text classifier using trained SVM model"""
    
    def __init__(self, model, vectorizer, extractor, scaler):
        self.model = model
        self.vectorizer = vectorizer
        self.extractor = extractor
        self.scaler = scaler
    
    def predict_probability(self, text):
        """Predict English probability for a text"""
        try:
            # Extract statistical features
            stat_features = np.array([self.extractor.extract_features(text)])
            
            # Extract TF-IDF features
            tfidf_features = self.vectorizer.transform([text]).toarray()
            
            # Combine features
            combined_features = np.hstack([stat_features, tfidf_features])
            
            # Scale features
            scaled_features = self.scaler.transform(combined_features)
            
            # Get probability
            probabilities = self.model.predict_proba(scaled_features)[0]
            
            # Return English probability (class 1)
            return float(probabilities[1])
        except Exception as e:
            print(f"Prediction error: {e}")
            return 0.0


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route('/')
def home():
    """Serve the main HTML page"""
    return render_template('index.html')


@app.route('/encrypt', methods=['POST'])
def encrypt():
    """Encrypt plaintext with MiniAES"""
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
    """Bruteforce decrypt ciphertext using ML model"""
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
            
            except Exception as e:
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
    """Decrypt with specific key"""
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
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': calibrated_svm is not None
    })


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 Starting MiniAES Bruteforce Server...")
    print("=" * 60)
    print("📍 Access the app at: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
