import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import joblib
import logging
import matplotlib.pyplot as plt
import seaborn as sns

class DataPreprocessor:
    def __init__(self):
        self.scaler = RobustScaler()
        self.model = SGDClassifier(
            loss='log_loss',
            class_weight={1: 0.3, 0: 3},  # Увеличиваем вес Attack (0) в 10 раз
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
            tol=1e-3  # Критерий остановки
        )
        self.required_features = [
            'flowduration', 'totalfwdpackets', 'totalbackwardpackets',
            'totallengthoffwdpackets', 'totallengthofbwdpackets',
            'flowbytess', 'flowpacketss', 'fwdiattotal', 'bwdiattotal',
            'fwdpshflags', 'bwdpshflags', 'ackflagcount', 'synflagcount'
        ]
        self.feature_names = []
        self.labels = None
        self.class_weights = None
        self.classes = np.array([1, 0])  # BENIGN=1 (Normal), Attack=0
        self.processed_df = None

    def _safe_process(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.replace([np.inf, -np.inf], np.nan)
        return df.fillna(df.median())

    def _clean_labels(self, labels: pd.Series) -> np.ndarray:
        cleaned = (
            labels
            .str.upper()
            .str.strip()
            .str.replace(r'[^A-Z0-9_]', ' ', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
            .str.replace(' ', '_')
            .replace({'BENIGN': 'BENIGN'}, regex=True)
            .fillna('ATTACK')
        )
        return np.where(cleaned == 'BENIGN', 1, 0)  # 1=Normal, 0=Attack

    def preprocess(self, df: pd.DataFrame, labels_col: str = 'label') -> np.ndarray:
        try:
            if labels_col in df.columns:
                raw_labels = df[labels_col]
                self.labels = self._clean_labels(raw_labels)
                df = df.drop(columns=[labels_col])
                self.class_weights = compute_class_weight(
                    'balanced',
                    classes=self.classes,
                    y=self.labels
                )
                self.model.class_weight = {1: self.class_weights[0], 0: self.class_weights[1]}

            self.feature_names = [col for col in self.required_features if col in df.columns]
            self.processed_df = self._safe_process(df[self.feature_names])
            X = self.scaler.fit_transform(self.processed_df.astype(np.float32))

            batch_size = 100000
            for i in range(0, len(X), batch_size):
                X_batch = X[i:i+batch_size]
                y_batch = self.labels[i:i+batch_size]
                
                if i == 0:
                    self.model.partial_fit(X_batch, y_batch, classes=self.classes)
                else:
                    self.model.partial_fit(X_batch, y_batch)

            return X

        except Exception as e:
            logging.error(f"Preprocess error: {str(e)}", exc_info=True)
            raise

    def evaluate(self):
        if self.processed_df is not None and self.labels is not None:
            try:
                X_test = pd.DataFrame(self.processed_df, columns=self.feature_names)
                X_test = self.scaler.transform(X_test.astype(np.float32))
                
                y_pred = self.model.predict(X_test)
                y_true = self.labels
                
                print("\nClassification Report (ML Filter):")
                print(classification_report(
                    y_true, 
                    y_pred, 
                    target_names=['Attack', 'Normal'],  # Порядок изменен
                    zero_division=0
                ))
                
                plt.figure(figsize=(10, 6))
                sns.heatmap(
                    confusion_matrix(y_true, y_pred),
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=['Attack', 'Normal'],
                    yticklabels=['Attack', 'Normal']
                )
                plt.title('ML Filter Confusion Matrix')
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.savefig('ml_confusion_matrix.png')
                plt.close()

            except Exception as e:
                logging.error(f"Evaluation error: {str(e)}", exc_info=True)
                raise

    def save_artifacts(self, path: str):
        joblib.dump({
            "scaler": self.scaler,
            "model": self.model,
            "features": self.feature_names,
            "class_weights": self.class_weights
        }, path)
