import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader
import torch
import logging

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length=10):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length + 1

    def __getitem__(self, idx):
        end_idx = idx + self.seq_length
        x = self.data[idx:end_idx, :-1] #Все признаки кроме метки
        y = self.data[end_idx-1, -1] #Метка последнего элемента
        return torch.FloatTensor(x), torch.FloatTensor([y])

class DLDataHandler:
    def __init__(self, seq_length=10, batch_size=64):
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def _preprocess_categorical(self, df):
        categorical_cols = [
            'flowid', 'sourceip', 'destinationip', 'protocol', 'timestamp'
        ]
        
        for col in categorical_cols:
            if col in df.columns:
                if col == 'timestamp':
                    try:
                        # Гибкий парсинг временных меток
                        df[col] = pd.to_datetime(
                            df[col],
                            errors='coerce',
                            format='mixed'
                        )
                        
                        # Заполнение пропусков
                        valid_ts = df[col].dropna()
                        if not valid_ts.empty:
                            median_ts = valid_ts.median()
                            df[col] = df[col].fillna(median_ts)
                            df[col] = (df[col].astype('int64') // 10**9).astype(int)
                        else:
                            df.drop(col, axis=1, inplace=True)
                            logging.warning(f"Column {col} dropped (all NaT)")
                            
                    except Exception as e:
                        df.drop(col, axis=1, inplace=True)
                        logging.error(f"Timestamp processing failed: {str(e)}")
                else:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
        
        return df

    def prepare_loaders(self, data_path):
        try:
            df = pd.read_csv(data_path, low_memory=False)
            df = self._preprocess_categorical(df)
            df['label'] = df['label'].astype(int)
            
            # Обработка числовых признаков
            numeric_cols = df.select_dtypes(include=np.number).columns.drop('label', errors='ignore')
            
            # Проверка и замена бесконечных значений
            if df[numeric_cols].replace([np.inf, -np.inf], np.nan).isna().any().any():
                logging.warning("Replacing infinite/nan values with median...")
                df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

            # Нормализация
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
            
            # Проверка на корректность данных
            if not np.isfinite(df[numeric_cols].values).all():
                raise ValueError("Non-finite values detected after preprocessing")
                
            # Формирование датасета
            data = df[numeric_cols.append(pd.Index(['label']))].values.astype(np.float32)
            
            # Разделение данных
            train_data, test_data = train_test_split(
                data, 
                test_size=0.2, 
                random_state=42,
                stratify=data[:, -1]
            )
            
            # DataLoader
            train_loader = DataLoader(
                TimeSeriesDataset(train_data, self.seq_length),
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=4
            )
            
            test_loader = DataLoader(
                TimeSeriesDataset(test_data, self.seq_length),
                batch_size=self.batch_size,
                shuffle=False
            )
            
            return train_loader, test_loader, len(numeric_cols)
            
        except Exception as e:
            logging.error(f"Data preparation error: {str(e)}")
            raise
