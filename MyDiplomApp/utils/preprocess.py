import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, RobustScaler
import logging
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DataPreprocessor")

def normalize_name(name: str) -> str:
    return re.sub(r'[\W_]+', '', str(name).strip().lower())

def preprocess_ml(raw_df: pd.DataFrame, scaler: RobustScaler) -> np.ndarray:
    try:
        raw_df.columns = [normalize_name(col) for col in raw_df.columns]
        raw_df = raw_df.drop(
            columns=['destinationip', 'protocol', 'flowid', 'timestamp'],
            errors='ignore'
        )
        
        ml_features = [
            'flowduration', 'totalfwdpackets', 'totalbackwardpackets',
            'totallengthoffwdpackets', 'totallengthofbwdpackets',
            'flowbytess', 'flowpacketss', 'fwdiattotal', 'bwdiattotal',
            'fwdpshflags', 'bwdpshflags', 'ackflagcount', 'synflagcount'
        ]
        
        missing = [feat for feat in ml_features if feat not in raw_df.columns]
        if missing:
            raise ValueError(f"Отсутствуют фичи: {missing}")
        
        df = raw_df[ml_features].replace([np.inf, -np.inf], np.nan)
        df = df.fillna(raw_df[ml_features].median())
        return scaler.transform(df)
    
    except Exception as e:
        logger.error(f"Ошибка ML-обработки: {str(e)}")
        raise

class DLDataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = RobustScaler()

    def _process_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(columns=['benign', 'attack', 'label'], errors='ignore')
        categorical_features = ['sourceip', 'destinationip', 'protocol', 'flowid']
        for col in categorical_features:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df['timestamp'] = df['timestamp'].apply(lambda x: x.timestamp() if pd.notnull(x) else 0)
        
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        return df.replace([np.inf, -np.inf], np.nan).fillna(0)

    def preprocess_dl(self, raw_df: pd.DataFrame) -> torch.Tensor:
        try:
            df = raw_df.copy()
            df.columns = [normalize_name(col) for col in df.columns]
            df = self._process_categorical(df)
            df = df.astype(np.float32)
            numeric_cols = df.select_dtypes(include=[np.float32]).columns
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
            return torch.tensor(df.values, dtype=torch.float32).unsqueeze(1)
        except Exception as e:
            logger.error(f"Ошибка DL-обработки: {str(e)}")
            raise