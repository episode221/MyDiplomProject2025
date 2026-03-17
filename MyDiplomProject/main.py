import argparse
import logging
import pandas as pd
from pathlib import Path
from ML_training import CSVDataLoader, DataPreprocessor
from DL_training.data_handler import DLDataHandler
from DL_training.model_builder import DLModelBuilder
import joblib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, 
                      choices=["TrafficLabelling", "MachineLearningCSV"])
    parser.add_argument("--skip_ml", action="store_true",
                      help="Skip ML model training")
    parser.add_argument("--batch_size", type=int, default=1024, help="Batch size for DL training")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--seq_len", type=int, default=10, help="Sequence length for time series")
    args = parser.parse_args()

    try:
        # Инициализация путей
        data_dir = Path("data")
        models_dir = Path("models")
        data_dir.mkdir(exist_ok=True)
        models_dir.mkdir(exist_ok=True)

        # Загрузка данных
        loader = CSVDataLoader()
        raw_df = loader.load_data(args.dataset)
        
        if raw_df.empty:
            raise ValueError("Loaded empty dataset!")
        logging.info(f"Successfully loaded {len(raw_df)} records")

        # Обработка ML
        ml_model_path = models_dir / f"{args.dataset}_ml_model.joblib"
        dl_input_path = data_dir / f"{args.dataset}_dl_input.csv"
        
        if not args.skip_ml:
            # Полный цикл ML обработки
            preprocessor = DataPreprocessor()
            X = preprocessor.preprocess(raw_df, labels_col='label')
            preprocessor.save_artifacts(ml_model_path)
            preprocessor.evaluate()

            # Фильтрация аномалий
            anomalies_mask = preprocessor.model.predict(X) == 0
            dl_input_df = raw_df[anomalies_mask].copy()
        else:
            # Пропуск ML обработки
            logging.warning("Skipping ML processing. Using full dataset")
            dl_input_df = raw_df.copy()

        # Подготовка данных для DL
        dl_input_df['label'] = dl_input_df['label'].map({'BENIGN': 1, 'ATTACK': 0}).fillna(0)
        dl_input_df.to_csv(dl_input_path, index=False)
        logging.info(f"Prepared {len(dl_input_df)} samples for DL")

        # Обучение DL модели
        dl_handler = DLDataHandler(
            seq_length=args.seq_len,
            batch_size=args.batch_size
        )
        train_loader, test_loader, n_features = dl_handler.prepare_loaders(dl_input_path)
        
        dl_model = DLModelBuilder(n_features)
        dl_model.train(
            train_loader, 
            test_loader, 
            epochs=args.epochs,
            model_name=f"{args.dataset}_dl_model"
        )

    except Exception as e:
        logging.error(f"Critical error: {str(e)}", exc_info=True)

if __name__ == "__main__":
    main()
