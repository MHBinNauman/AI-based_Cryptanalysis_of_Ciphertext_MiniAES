"""
Model Loader
Handles loading of the trained ML model with compatibility fixes.
"""

import pickle
import os
from .feature_extractor import TextFeatureExtractor


class CustomUnpickler(pickle.Unpickler):
    """
    Custom unpickler that remaps TextFeatureExtractor from any module.

    This is needed because the model was trained in a Jupyter notebook
    where classes are defined in __main__, but we need to load them
    in a different module context.
    """

    def find_class(self, module, name):
        # Remap TextFeatureExtractor from any module to our local class
        if name == 'TextFeatureExtractor':
            return TextFeatureExtractor
        return super().find_class(module, name)


def load_model(model_path):
    """
    Load the trained ML model with automatic compatibility handling.

    Args:
        model_path (str): Path to the pickle file

    Returns:
        dict: Model package containing 'model', 'vectorizer', 'scaler', 'extractor'
              or None if loading fails
    """
    if not os.path.exists(model_path):
        print(f"[X] Model file not found: {model_path}")
        return None

    print("\n" + "=" * 60)
    print("[*] LOADING MODEL...")
    print("=" * 60)

    # Try custom unpickler first
    try:
        print("Attempting custom unpickler (handles class remapping)...")
        with open(model_path, 'rb') as f:
            model_package = CustomUnpickler(f).load()
        print("[OK] Loaded with custom unpickler")
        return model_package

    except Exception as e:
        print(f"[!] Custom unpickler failed: {e}")

    # Try standard pickle load
    try:
        print("Attempting standard pickle.load()...")
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        print("[OK] Loaded with standard pickle")
        return model_package

    except Exception as e:
        print(f"[!] Standard load failed: {e}")

    # Try with latin1 encoding
    try:
        print("Attempting pickle.load() with encoding='latin1'...")
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f, encoding='latin1')
        print("[OK] Loaded with latin1 encoding")
        return model_package

    except Exception as e:
        print(f"[!] Latin1 encoding failed: {e}")

    # Try with bytes encoding
    try:
        print("Attempting pickle.load() with encoding='bytes'...")
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f, encoding='bytes')
        print("[OK] Loaded with bytes encoding")
        return model_package

    except Exception as e:
        print(f"[X] All loading methods failed!")
        print("\nSolutions:")
        print("  1. Run 'python check_model.py' to diagnose the issue")
        print("  2. Re-export the model from your Jupyter notebook")
        print("  3. Make sure the file isn't corrupted")
        return None

