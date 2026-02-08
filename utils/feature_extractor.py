"""
Text Feature Extractor
Extracts statistical features from text for ML classification.
"""

import math
from collections import Counter


class TextFeatureExtractor:
    """
    Feature extractor for text analysis.

    Extracts 25 statistical features from text for use in
    machine learning classification models.
    """

    def extract_features(self, text):
        """
        Extract 25 statistical features from text.

        Args:
            text (str): Input text to analyze

        Returns:
            list: List of 25 numerical features
        """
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
        entropy = -sum((count/total) * math.log2(count/total)
                      for count in char_counts.values() if count > 0)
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

