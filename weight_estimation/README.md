# WEIGHT ESTIMATION FROM VIDEOS

## Retrieving the models from Kaggle
1. Go to https://www.kaggle.com/nadialahya/code
2. Both models are WORKING (registering the R3D-18 model didn't work)
- Simply go to the desired model
- Go to the Edit tab
- Run the cells

## Retrieving the models from the Kaggle dataset for use on Colab
1. Download the `kaggle_NadiaLahya.json` file
2. Upload the `kaggle_NadiaLahya.json` file to Colab
```python
from google.colab import files
files.upload()
```
3. Move the file to the correct folder and configure Kaggle
```python
import os
import shutil

os.makedirs("/root/.kaggle", exist_ok=True)
shutil.move("kaggle_NadiaLahya.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 600)
```
4. Download the Kaggle dataset
```bash
!kaggle datasets download -d nadialahya/dataset-weight-estimation
```
5. Unzip the file
python
```python
import zipfile

with zipfile.ZipFile("dataset-weight-estimation.zip", 'r') as zip_ref:
    zip_ref.extractall("dataset")
```
6. Check the content
```python
for root, dirs, files in os.walk("dataset/dataset_weight_estimation"):
    for name in dirs:
        print("📁 Directory:", os.path.join(root, name))
    for f in files:
        print("📄 File:", os.path.join(root, f))
```