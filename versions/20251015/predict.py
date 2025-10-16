import logging
import os
import sys
from datetime import datetime
import glob
import json
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import dill

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

# Вычисление пути к корневой папке проекта

path = os.environ.get('PROJECT_PATH', '.')


# Функции препроцессинга
def filter_data(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_drop = [
        'id', 'url', 'region', 'region_url', 'price', 'manufacturer',
        'image_url', 'description', 'posting_date', 'lat', 'long'
    ]
    return df.drop(columns=columns_to_drop, axis=1, errors='ignore')

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    def calculate_outliers(data):
        q25 = data.quantile(0.25)
        q75 = data.quantile(0.75)
        iqr = q75 - q25
        bounds = (q25 - 1.5 * iqr, q75 + 1.5 * iqr)
        return bounds

    df = df.copy()
    if 'year' in df.columns:
        boundaries = calculate_outliers(df['year'])
        df.loc[df['year'] < boundaries[0], 'year'] = round(boundaries[0])
        df.loc[df['year'] > boundaries[1], 'year'] = round(boundaries[1])
    return df

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    def short_model(x):
        if not pd.isna(x):
            return x.lower().split(' ')[0]
        else:
            return x

    df = df.copy()
    if 'model' in df.columns:
        df.loc[:, 'short_model'] = df['model'].apply(short_model)
    if 'year' in df.columns:
        df.loc[:, 'age_category'] = df['year'].apply(lambda x: 'new' if x > 2013 else ('old' if x < 2006 else 'average'))
    return df

# Препроцессор
numerical_features = make_column_selector(dtype_include=['int64', 'float64'])
categorical_features = make_column_selector(dtype_include=object)

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

column_transformer = ColumnTransformer(transformers=[
    ('numerical', numerical_transformer, numerical_features),
    ('categorical', categorical_transformer, categorical_features)
])

preprocessor = Pipeline(steps=[
    ('filter', FunctionTransformer(filter_data)),
    ('outlier_remover', FunctionTransformer(remove_outliers)),
    ('feature_creator', FunctionTransformer(create_features)),
    ('column_transformer', column_transformer)
])

def load_model() -> Pipeline:
    """Загружает последнюю обученную модель из папки data/models."""
    models_dir = os.path.join(path, 'data', 'models')
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f"Directory {models_dir} does not exist")
    model_files = glob.glob(os.path.join(models_dir, '*.pkl'))
    if not model_files:
        raise FileNotFoundError(f"No model files found in {models_dir}")
    latest_model_file = max(model_files, key=os.path.getctime)
    with open(latest_model_file, 'rb') as file:
        model = dill.load(file)
    logging.info(f"Loaded model from {latest_model_file}")
    return model

def load_test_data() -> list[pd.DataFrame]:
    """Загружает все JSON-файлы из папки data/test."""
    test_dir = os.path.join(path, 'data', 'test')
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Directory {test_dir} does not exist")
    test_files = glob.glob(os.path.join(test_dir, '*.json'))
    if not test_files:
        raise FileNotFoundError(f"No JSON files found in {test_dir}")
    data_list = []
    for file_path in test_files:
        try:
            with open(file_path, 'r') as file:
                json_data = json.load(file)
            # Если JSON содержит список объектов, преобразуем его в DataFrame
            if isinstance(json_data, list):
                df = pd.DataFrame(json_data)
            else:
                # Если JSON - это один объект, преобразуем в список для DataFrame
                df = pd.DataFrame([json_data])
            df['source_file'] = os.path.basename(file_path)  # Добавляем имя файла для идентификации
            data_list.append(df)
        except json.JSONDecodeError as e:
            logging.error(f"Failed to parse JSON file {file_path}: {str(e)}")
            continue
    if not data_list:
        raise ValueError(f"No valid JSON files were loaded from {test_dir}")
    logging.info(f"Loaded {len(data_list)} JSON files from {test_dir}")
    return data_list

def make_predictions(model: Pipeline, data_list: list[pd.DataFrame]) -> pd.DataFrame:
    """Делает предсказания для всех объектов в списке DataFrame."""
    predictions = []
    for df in data_list:
        X = df.copy()  # Тестовые данные без price_category
        try:
            y_pred = model.predict(X)
            df['prediction'] = y_pred
            predictions.append(df)
        except Exception as e:
            logging.error(f"Error making predictions for {df['source_file'].iloc[0]}: {str(e)}")
            continue
    if not predictions:
        raise ValueError("No predictions were made due to errors")
    combined_df = pd.concat(predictions, ignore_index=True)
    logging.info(f"Made predictions for {len(combined_df)} objects")
    return combined_df

def save_predictions(df: pd.DataFrame) -> None:
    """Сохраняет предсказания в CSV в папке data/predictions."""
    predictions_dir = os.path.join(path, 'data', 'predictions')
    if not os.path.exists(predictions_dir):
        os.makedirs(predictions_dir)
        logging.info(f"Created directory {predictions_dir}")
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    file_name = f'predictions_{timestamp}.csv'
    file_path = os.path.join(predictions_dir, file_name)
    df.to_csv(file_path, index=False)
    logging.info(f"Predictions saved to {file_path}")

def predict() -> None:
    """Основная функция для предсказаний."""
    model = load_model()
    data_list = load_test_data()
    predictions_df = make_predictions(model, data_list)
    save_predictions(predictions_df)

if __name__ == '__main__':
    predict()