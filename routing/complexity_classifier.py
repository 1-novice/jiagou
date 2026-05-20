import pickle
import os
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from config.settings import settings
from config.logging_config import logger

class ComplexityClassifier:
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.model_path = f"{settings.MODEL_CACHE_DIR}/complexity_classifier.pkl"
        self._initialize()

    def _initialize(self):
        if os.path.exists(self.model_path):
            self._load_model()
        else:
            self._train_default_model()

    def _train_default_model(self):
        try:
            training_data = [
                ("What is Python?", 0),
                ("Is this positive or negative?", 0),
                ("Classify this as spam or not spam", 0),
                ("Extract the names from this text", 1),
                ("Summarize this article", 1),
                ("What are the main points?", 0),
                ("Explain this code snippet", 1),
                ("Translate this to Chinese", 0),
                ("Find all entities in this document", 1),
                ("What is the sentiment?", 0),
                ("Compare and contrast these two approaches", 1),
                ("List the key benefits", 0),
                ("Debug this function and suggest fixes", 1),
                ("Is this text about sports?", 0),
                ("Extract all dates and locations", 1),
                ("Write a function to sort a list", 1),
                ("Categorize this review", 0),
                ("Explain why this code fails", 1),
                ("What does this acronym mean?", 0),
                ("Analyze the complexity of this algorithm", 1),
            ]
            
            texts, labels = zip(*training_data)
            
            self.vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
            X_train = self.vectorizer.fit_transform(texts)
            
            self.classifier = LogisticRegression(max_iter=200, random_state=42)
            self.classifier.fit(X_train, labels)
            
            self._save_model()
            logger.info("Default complexity classifier trained successfully")
        except Exception as e:
            logger.error(f"Failed to train default model: {e}")
            self.classifier = None
            self.vectorizer = None

    def _save_model(self):
        try:
            with open(self.model_path, 'wb') as f:
                pickle.dump({
                    'vectorizer': self.vectorizer,
                    'classifier': self.classifier
                }, f)
            logger.info(f"Model saved to {self.model_path}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")

    def _load_model(self):
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
                self.vectorizer = model_data['vectorizer']
                self.classifier = model_data['classifier']
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._train_default_model()

    def predict_complexity(self, texts: List[str], task_type: str) -> Tuple[bool, float]:
        if not self.classifier or not self.vectorizer:
            return False, 0.5

        try:
            combined_text = " ".join(texts)
            full_text = f"{task_type}: {combined_text}"
            
            X = self.vectorizer.transform([full_text])
            prediction = self.classifier.predict(X)[0]
            probability = self.classifier.predict_proba(X)[0][1]
            
            is_complex = bool(prediction == 1)
            
            if task_type == "code_explanation":
                is_complex = True
                probability = max(probability, 0.8)
            elif task_type == "text_classification":
                is_complex = False
                probability = min(probability, 0.3)
            
            logger.info(f"Complexity prediction: is_complex={is_complex}, probability={probability:.4f}")
            return is_complex, float(probability)
        except Exception as e:
            logger.error(f"Failed to predict complexity: {e}")
            return False, 0.5

    def classify_request(self, texts: List[str], task_type: str) -> str:
        is_complex, probability = self.predict_complexity(texts, task_type)
        
        if len(texts) > 10:
            is_complex = True
        
        return "large_model" if is_complex else "small_model"

complexity_classifier = ComplexityClassifier()