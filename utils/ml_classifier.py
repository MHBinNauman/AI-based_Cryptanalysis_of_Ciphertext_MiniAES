"""
ML English Classifier
Machine learning-based English text classifier using trained SVM model.
"""

import numpy as np


class MLEnglishClassifierSVM:
    """
    ML-based English text classifier using trained SVM model.

    Uses a combination of TF-IDF features and statistical features
    to predict whether text is valid English.

    Attributes:
        model: Trained sklearn classifier (CalibratedClassifierCV)
        vectorizer: TfidfVectorizer for text feature extraction
        extractor: TextFeatureExtractor for statistical features
        scaler: StandardScaler for feature normalization
    """

    def __init__(self, model, vectorizer, extractor, scaler):
        """
        Initialize the classifier with pre-trained components.

        Args:
            model: Trained sklearn classifier
            vectorizer: Fitted TfidfVectorizer
            extractor: TextFeatureExtractor instance
            scaler: Fitted StandardScaler
        """
        self.model = model
        self.vectorizer = vectorizer
        self.extractor = extractor
        self.scaler = scaler

    def predict_probability(self, text):
        """
        Predict the probability that text is valid English.

        Args:
            text (str): Text to classify

        Returns:
            float: Probability (0-1) that text is English
        """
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

