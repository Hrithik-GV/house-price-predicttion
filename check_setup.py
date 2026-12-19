import sys

import fastapi
import joblib
import matplotlib
import numpy
import pandas
import sklearn
import uvicorn

print("Python executable:", sys.executable)
print("Pandas version:", pandas.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("All required Python libraries imported successfully.")