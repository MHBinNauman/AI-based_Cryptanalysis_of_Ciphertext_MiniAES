"""
Model Compatibility Checker and Fixer
This script checks your pickle file and attempts to fix compatibility issues.
"""

import pickle
import sys
import os
import math
from collections import Counter
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning)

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
# CUSTOM UNPICKLER (Remaps TextFeatureExtractor from any module)
# ============================================================
class CustomUnpickler(pickle.Unpickler):
    """Custom unpickler that remaps TextFeatureExtractor to our local class"""

    def find_class(self, module, name):
        # Remap TextFeatureExtractor from any module to our local class
        if name == 'TextFeatureExtractor':
            return TextFeatureExtractor
        return super().find_class(module, name)


# Model path - check both old and new locations
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'english_classifier_svm.pkl')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = 'english_classifier_svm.pkl'

print("=" * 60)
print("[*] MODEL COMPATIBILITY CHECKER")
print("=" * 60)

# Check if file exists
if not os.path.exists(MODEL_PATH):
    print(f"[X] ERROR: File not found!")
    print(f"    Checked: {MODEL_PATH}")
    print("\nMake sure:")
    print("  1. The model file is in the 'models/' folder")
    print("  2. Or in the same folder as this script")
    sys.exit(1)

print(f"[OK] File found: {MODEL_PATH}")
print(f"     Size: {os.path.getsize(MODEL_PATH):,} bytes")

# Try to load with different pickle protocols
print("\n" + "=" * 60)
print("[*] ATTEMPTING TO LOAD MODEL")
print("=" * 60)

# Method 1: Custom unpickler (handles TextFeatureExtractor from any module)
print("\n[1] Trying custom unpickler (handles class remapping)...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = CustomUnpickler(f).load()
    print("    [OK] SUCCESS with custom unpickler!")

    # Check contents
    print("\n[*] Model package contents:")
    if isinstance(model_package, dict):
        for key in model_package.keys():
            print(f"    - {key}: {type(model_package[key])}")
    else:
        print(f"    - Type: {type(model_package)}")

    # Resave with standard pickle for future compatibility
    print("\n[*] Resaving model for future compatibility...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"    [OK] Saved to '{MODEL_PATH}'")

    sys.exit(0)

except Exception as e:
    print(f"    [X] Failed: {e}")

# Method 2: Standard pickle load (backup)
print("\n[2] Trying standard pickle.load()...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f)
    print("    [OK] SUCCESS with standard pickle!")

    # Check contents
    print("\n[*] Model package contents:")
    if isinstance(model_package, dict):
        for key in model_package.keys():
            print(f"    - {key}: {type(model_package[key])}")
    else:
        print(f"    - Type: {type(model_package)}")

    sys.exit(0)
    
except Exception as e:
    print(f"    [X] Failed: {e}")

# Method 3: Try with latin1 encoding
print("\n[3] Trying with latin1 encoding...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f, encoding='latin1')
    print("    [OK] SUCCESS with latin1 encoding!")

    # Save with standard protocol
    print("\n[*] Saving fixed version...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("    [OK] Fixed model saved!")

    sys.exit(0)
    
except Exception as e:
    print(f"    [X] Failed: {e}")

# Method 4: Try with bytes encoding
print("\n[4] Trying with bytes encoding...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f, encoding='bytes')
    print("    [OK] SUCCESS with bytes encoding!")

    # Save with standard protocol
    print("\n[*] Saving fixed version...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("    [OK] Fixed model saved!")

    sys.exit(0)
    
except Exception as e:
    print(f"    [X] Failed: {e}")

# If all methods fail
print("\n" + "=" * 60)
print("[X] ALL METHODS FAILED")
print("=" * 60)
print("\nPossible issues:")
print("  1. File is corrupted")
print("  2. File was created with incompatible Python version")
print("  3. File is not a pickle file")
print("  4. File uses custom classes not available")

print("\nSolutions:")
print("  1. Re-download the model file")
print("  2. Re-train the model with your current Python version")
print("  3. Check if the file was saved correctly in your notebook")

print(f"\nFile info:")
print(f"  Path: {os.path.abspath(MODEL_PATH)}")
print(f"  Size: {os.path.getsize(MODEL_PATH):,} bytes")

# Try to read first few bytes
print("\nFirst 20 bytes (hex):")
with open(MODEL_PATH, 'rb') as f:
    first_bytes = f.read(20)
    print(f"  {first_bytes.hex()}")
    print(f"  ASCII: {repr(first_bytes)}")
