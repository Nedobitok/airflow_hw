import os
import sys
import datetime as dt
from airflow.models import DAG
from airflow.operators.python import PythonOperator

sys.path.append('/opt/airflow/modules')
sys.path.append('/opt/airflow/data/models')
sys.path.append('/opt/airflow/data/predictions')
sys.path.append('/opt/airflow/data/test')
path = '/opt/airflow'
os.environ['PROJECT_PATH'] = path
sys.path.insert(0, path)

from modules.pipeline import pipeline
from modules.predict import predict

# Получаем путь из переменной окружения, задаваемой в docker-compose.yml
# PROJECT_PATH = os.environ.get('PROJECT_PATH', '/opt/airflow/airflow_hw')

# DAG parameters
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