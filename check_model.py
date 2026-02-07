"""
Model Compatibility Checker and Fixer
This script checks your pickle file and attempts to fix compatibility issues
"""

import pickle
import sys
import os

MODEL_PATH = 'english_classifier_svm.pkl'

print("=" * 60)
print("🔍 MODEL COMPATIBILITY CHECKER")
print("=" * 60)

# Check if file exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: File '{MODEL_PATH}' not found!")
    print("\nMake sure:")
    print("  1. The file is in the same folder as this script")
    print("  2. The filename is exactly 'english_classifier_svm.pkl'")
    sys.exit(1)

print(f"✅ File found: {MODEL_PATH}")
print(f"   Size: {os.path.getsize(MODEL_PATH):,} bytes")

# Try to load with different pickle protocols
print("\n" + "=" * 60)
print("🔧 ATTEMPTING TO LOAD MODEL")
print("=" * 60)

# Method 1: Standard pickle load
print("\n1️⃣  Trying standard pickle.load()...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f)
    print("   ✅ SUCCESS with standard pickle!")
    
    # Check contents
    print("\n📦 Model package contents:")
    if isinstance(model_package, dict):
        for key in model_package.keys():
            print(f"   • {key}: {type(model_package[key])}")
    else:
        print(f"   • Type: {type(model_package)}")
    
    sys.exit(0)
    
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Method 2: Try with encoding
print("\n2️⃣  Trying with latin1 encoding...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f, encoding='latin1')
    print("   ✅ SUCCESS with latin1 encoding!")
    
    # Save with standard protocol
    print("\n💾 Saving fixed version as 'english_classifier_svm_fixed.pkl'...")
    with open('english_classifier_svm_fixed.pkl', 'wb') as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("   ✅ Fixed model saved!")
    print("\n📝 Next steps:")
    print("   1. Rename 'english_classifier_svm_fixed.pkl' to 'english_classifier_svm.pkl'")
    print("   2. Or update app.py line 20 to use 'english_classifier_svm_fixed.pkl'")
    print("   3. Restart the Flask server")
    
    sys.exit(0)
    
except Exception as e:
    print(f"   ❌ Failed: {e}")

# Method 3: Try with bytes encoding
print("\n3️⃣  Trying with bytes encoding...")
try:
    with open(MODEL_PATH, 'rb') as f:
        model_package = pickle.load(f, encoding='bytes')
    print("   ✅ SUCCESS with bytes encoding!")
    
    # Save with standard protocol
    print("\n💾 Saving fixed version as 'english_classifier_svm_fixed.pkl'...")
    with open('english_classifier_svm_fixed.pkl', 'wb') as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print("   ✅ Fixed model saved!")
    print("\n📝 Next steps:")
    print("   1. Rename 'english_classifier_svm_fixed.pkl' to 'english_classifier_svm.pkl'")
    print("   2. Or update app.py line 20 to use 'english_classifier_svm_fixed.pkl'")
    print("   3. Restart the Flask server")
    
    sys.exit(0)
    
except Exception as e:
    print(f"   ❌ Failed: {e}")

# If all methods fail
print("\n" + "=" * 60)
print("❌ ALL METHODS FAILED")
print("=" * 60)
print("\nPossible issues:")
print("  1. File is corrupted")
print("  2. File was created with incompatible Python version")
print("  3. File is not a pickle file")
print("  4. File uses custom classes not available")

print("\n💡 Solutions:")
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
