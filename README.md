# Crime in Los Angeles
Final project, Programming for Data Science (ESILV).
 
**Team:** Maximilien STUDER, Romain RUAN, Matthieu ROPITEAU
 
## Data
LAPD "Crime Data from 2020" (data.lacity.org), analysed for 2020-2021.
Download the CSV as `Crime_Data_from_2020_to_Present.csv` next to the notebook.
 
## Run
    pip install pandas plotly dash mlxtend prophet scikit-learn xgboost
Open `data_crimes.ipynb`, run all cells, then open http://127.0.0.1:8050
 
## Contents
1. Exploration and cleaning
2. Crimes by area and year (grouping)
3. Association rules (FP-Growth)
4. Monthly forecast (Prophet)
5. Vehicle theft hotspots (OPTICS)
6. Dash dashboard and HTML export (`data_crimes.html`)
 
