import logging
import pandas as pd
import joblib
import torch
import numpy as np
import io
import chardet
from fastapi import FastAPI, UploadFile, File, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.encoders import jsonable_encoder
from typing import List
from model import LSTMModel
from utils.preprocess import preprocess_ml, DLDataPreprocessor, normalize_name
from utils.visualize import generate_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TrafficAnalyzer")

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Конфигурация моделей
ML_MODEL_PATH = "models/TrafficLabelling_ml_model.joblib"
DL_MODEL_PATH = "models/TrafficLabelling_dl_model_best.pth"
DL_INPUT_SIZE = 84
DL_HIDDEN_SIZE = 128
DL_NUM_LAYERS = 2

# Загрузка моделей
try:
    ml_pipeline = joblib.load(ML_MODEL_PATH)
    ML_SCALER = ml_pipeline["scaler"]
    ML_MODEL = ml_pipeline["model"]

    DL_MODEL = LSTMModel(DL_INPUT_SIZE, DL_HIDDEN_SIZE, DL_NUM_LAYERS)
    DL_MODEL.load_state_dict(torch.load(DL_MODEL_PATH))
    DL_MODEL.eval()
    logger.info("Модели успешно загружены")
except Exception as e:
    logger.error(f"Ошибка загрузки моделей: {str(e)}")
    raise

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze")
async def analyze_traffic(files: List[UploadFile] = File(..., alias="files")):
    try:
        logger.info("1. Загрузка данных")
        dfs = []
        
        for file in files:
            raw_data = await file.read()
            result = chardet.detect(raw_data)
            encoding = result['encoding'] or 'utf-8'
            
            try:
                df = pd.read_csv(
                    io.BytesIO(raw_data),
                    encoding=encoding,
                    on_bad_lines='skip',
                    engine='python'
                )
                dfs.append(df)
            except Exception as e:
                logger.error(f"Ошибка чтения файла {file.filename}: {str(e)}")
                continue
        
        if not dfs:
            raise ValueError("Нет данных для анализа")
        
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"2. Прочитано строк: {len(df)}")

        # Нормализация названий колонок
        df.columns = [normalize_name(col) for col in df.columns]
        logger.info(f"3. Колонки после нормализации: {df.columns.tolist()}")

        # Проверка наличия sourceip
        if 'sourceip' not in df.columns:
            raise ValueError(f"Столбец 'sourceip' отсутствует. Доступные колонки: {', '.join(df.columns)}")

        # Сохраняем метки и индексы
        original_indices = df.index.copy()
        labels = df['label'].copy() if 'label' in df.columns else pd.Series()

        # Удаление меток (benign, attack)
        label_patterns = ['benign', 'attack']
        label_cols = [col for col in df.columns if any(patt in col.lower() for patt in label_patterns)]
        df = df.drop(columns=label_cols, errors='ignore')

        # ML-обработка
        logger.info("4. Начало ML-обработки")
        X_ml = preprocess_ml(df, ML_SCALER)
        ml_pred = ML_MODEL.predict(X_ml)
        logger.info(f"5. Найдено аномалий: {sum(ml_pred == 0)}")

        # Формируем anomalies_df
        anomalies_mask = ml_pred == 0
        anomalies_df = df[anomalies_mask].copy()
        if not labels.empty:
            anomalies_df["label"] = labels.loc[original_indices[anomalies_mask]].reset_index(drop=True)
        else:
            anomalies_df["label"] = "unknown"

        # DL-обработка
        dl_results = []
        if not anomalies_df.empty and 'sourceip' in anomalies_df.columns:
            logger.info("6. Начало DL-обработки")
            preprocessor = DLDataPreprocessor()
            dl_data = anomalies_df.drop(columns=['label'], errors='ignore')
            X_dl = preprocessor.preprocess_dl(dl_data)
            
            with torch.no_grad():
                dl_pred = DL_MODEL(X_dl).cpu().numpy().flatten()
            
            anomalies_df["threat_score"] = np.round(dl_pred, 2)
            dl_results = anomalies_df.replace([np.inf, -np.inf, np.nan], 0).to_dict("records")

        # Формирование отчета
        logger.info("7. Формирование отчета")
        report = generate_report(df, df[ml_pred == 1], anomalies_df)
        
        return {
            "status": "success",
            "report": jsonable_encoder(report)
        }

    except Exception as e:
        logger.error(f"Ошибка: {str(e)}", exc_info=True)
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)