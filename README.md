# House Price Prediction System

A machine learning project that uses historical house sales in Chennai, India, to estimate a house’s sale price in rupees. The planned web app will accept six property details and return a price estimate.

## Project progress

| Phase | Task                                                | Status   |
| ----- | --------------------------------------------------- | -------- |
| 1     | Set up Python, dependencies, and Git                | Complete |
| 2     | Load and inspect the Chennai housing dataset        | Complete |
| 3     | Clean the house records and split them by sale date | Complete |
| 4     | Explore prices with three graphs                    | Complete |
| 5     | Train and compare regression models                 | complete |
| 6     | Build the FastAPI prediction endpoint               | next     |
| 7     | Build the React form and results page               | Planned  |
| 8     | Test and deploy the application                     | Planned  |

## Dataset and prediction inputs

The source CSV contains 7,109 property sales. Of these, 2,444 are labelled `House` before cleaning. Each house has a recorded sale price (`SALES_PRICE`), which becomes the prediction target `price_inr`.

| Input        | Prepared column | Meaning                                       |
| ------------ | --------------- | --------------------------------------------- |
| Location     | `location`      | Chennai neighbourhood                         |
| Floor area   | `area_sqft`     | Interior area in square feet                  |
| Bedrooms     | `bedrooms`      | Number of bedrooms                            |
| Bathrooms    | `bathrooms`     | Number of bathrooms                           |
| Property age | `property_age`  | Completed years between construction and sale |
| Parking      | `parking`       | Whether parking is available                  |

[Chennai housing dataset source](https://github.com/VigneshNedumaran/Chennai-House-Price-Prediction)

## Run the project in VS Code

Use Python 3.12 and a Windows Command Prompt terminal opened in the project root.

### 1. Set up the environment

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python check_setup.py
```

### 2. Download and inspect the data

```bat
curl.exe -fL "https://raw.githubusercontent.com/VigneshNedumaran/Chennai-House-Price-Prediction/HEAD/train-chennai-sale.csv" -o data\chennai_housing.csv
python inspect_data.py
```

The inspection script prints the dataset size, building types, sample house sales, and missing-value counts.

### 3. Prepare the training and test files

```bat
python prepare_data.py
```

The script selects houses, removes duplicate rows, corrects neighbourhood and parking spellings, calculates property age, and filters incomplete or invalid records. It saves the older sales to `data/processed/train.csv` and the newest roughly 20% to `data/processed/test.csv`. Sales from the same day stay together.

### 4. Generate the graphs

```bat
python explore_data.py
```

The script uses the training data and saves three charts in `reports/charts/`. Prices are displayed in lakh rupees, where ₹1 lakh equals ₹100,000.

## Exploratory data analysis

### House price distribution

Each bar counts the sales in a price range. The tallest bar identifies the most common range in the training data.

![Distribution of Chennai house sale prices](reports/charts/price_distribution.png)

### Median price by neighbourhood

Each bar shows the middle sale price for one neighbourhood. House sizes and other features can also vary across neighbourhoods.

![Median house sale price by neighbourhood](reports/charts/price_by_location.png)

### Floor area and sale price

Each dot represents one house sale. The vertical spread shows how much prices varied among homes with similar floor areas.

![Floor area versus house sale price](reports/charts/area_vs_price.png)

## Next milestone

## Model training and evaluation

The model estimates a historical Chennai house sale price in rupees using six inputs:
location, floor area, bedrooms, bathrooms, property age, and parking availability.

### Run the training script

From the project root, with the Python environment active and the processed CSVs
from Phase 3 available, run:

```bat
python train_model.py

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, FastAPI, and React.
