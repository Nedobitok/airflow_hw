import os
import datetime as dt
from airflow.models import DAG
from airflow.operators.python import PythonOperator
from modules.pipeline import pipeline
from modules.predict import predict

# Define base paths for the Docker container
AIRFLOW_HW_ROOT = '/opt/airflow/airflow_hw'
DATA_PATH = os.path.join(AIRFLOW_HW_ROOT, 'data')
MODELS_PATH = os.path.join(DATA_PATH, 'models')
TEST_DATA_PATH = os.path.join(DATA_PATH, 'test')

# Set global env vars (these propagate to tasks)
os.environ['PROJECT_PATH'] = AIRFLOW_HW_ROOT
os.environ['DATA_PATH'] = DATA_PATH
os.environ['MODELS_PATH'] = MODELS_PATH
os.environ['TEST_DATA_PATH'] = TEST_DATA_PATH

# DAG parameters (no 'env' here)
args = {
    'owner': 'airflow',
    'start_date': dt.datetime(2022, 6, 10),
    'retries': 1,
    'retry_delay': dt.timedelta(minutes=1),
    'depends_on_past': False,
}

# Define DAG
with DAG(
    dag_id='car_price_prediction',
    schedule="00 15 * * *",
    default_args=args,
) as dag:

    run_pipeline = PythonOperator(
        task_id='run_pipeline',
        python_callable=pipeline,
    )

    predict_task = PythonOperator(
        task_id='predict',
        python_callable=predict,
    )

    run_pipeline >> predict_task