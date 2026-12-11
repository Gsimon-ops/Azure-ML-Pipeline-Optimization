
import os
from azureml.data.dataset_factory import TabularDatasetFactory

url = (
    "https://automlsamplenotebookdata.blob.core.windows.net/"
    "automl-sample-notebook-data/bankmarketing_train.csv"
)

dataset = TabularDatasetFactory.from_delimited_files(path=url)
df = dataset.to_pandas_dataframe()

os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/bankmarketing_train.csv", index=False)

print("Dataset shape:", df.shape)
print("SUCCESS: Dataset exported")
