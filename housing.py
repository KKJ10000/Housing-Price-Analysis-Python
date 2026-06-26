# ============================================
# HOUSING PRICES - Using YOUR Netflix Skills
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------- SKILL 1: LOAD DATA -----------
housing = pd.read_csv('train.csv')

# ----------- SKILL 2: CHECK DATA -----------
print(housing.info())
print(housing.head())
print(housing.describe())

# ----------- SKILL 3: FIND MISSING -----------
missing = housing.isnull().sum()
print(missing[missing > 0])  # Only show columns with missing data

# ----------- SKILLS 4-5: CLEAN DATA -----------
# Fill missing values with median (like you did with ratings)
for col in ['LotFrontage', 'MasVnrArea', 'GarageYrBlt']:
    housing[col].fillna(housing[col].median(), inplace=True)

# Fill missing categorical with 'None' or 'Unknown'
for col in ['Alley', 'PoolQC', 'Fence', 'FireplaceQu']:
    housing[col].fillna('None', inplace=True)

# Drop columns with too many missing (>50%)
threshold = len(housing) * 0.5
housing = housing.dropna(thresh=threshold, axis=1)

# ----------- SKILL 6: CONVERT DATES -----------
# Housing data has NO dates - skip!

# ----------- SKILL 7: EXTRACT FROM TEXT -----------
# Extract year from garage year (like you extracted duration)
housing['GarageAge'] = housing['GarageYrBlt'].fillna(0)

# ----------- SKILL 8: COUNT VALUES -----------
print(housing['MSZoning'].value_counts())
print(housing['Neighborhood'].value_counts().head(10))

# ----------- SKILL 9: FILTER DATA -----------
expensive = housing[housing['SalePrice'] > 300000]
print(f"Expensive houses: {len(expensive)}")

large_houses = housing[housing['GrLivArea'] > 3000]
print(f"Large houses: {len(large_houses)}")

# ----------- SKILL 10: GROUP DATA -----------
# Average price by neighborhood (like rating groups)
price_by_neighborhood = housing.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=False)
print("Top 5 most expensive neighborhoods:")
print(price_by_neighborhood.head(5))

# ----------- SKILL 11: CREATE NEW COLUMNS -----------
# Total square footage (like num_of_actors)
housing['TotalSF'] = housing['TotalBsmtSF'] + housing['GrLivArea']

# House age (like decade)
housing['HouseAge'] = 2024 - housing['YearBuilt']

# Remodeled? (like is_usa flag)
housing['IsRemodeled'] = np.where(housing['YearRemodAdd'] > housing['YearBuilt'], 1, 0)

# ----------- SKILLS 12-14: VISUALIZE -----------
# SKILL 12: Bar chart - Most common neighborhoods
plt.figure(figsize=(12,6))
housing['Neighborhood'].value_counts().head(10).plot(kind='bar')
plt.title('Top 10 Most Common Neighborhoods')
plt.savefig('housing_neighborhoods.png')
plt.show()

# SKILL 13: Line chart - Price trend
plt.figure(figsize=(12,6))
housing.groupby('YearBuilt')['SalePrice'].mean().plot(kind='line', marker='o')
plt.title('Average Sale Price by Year Built')
plt.savefig('housing_price_trend.png')
plt.show()

# SKILL 14: Scatter plot - Living area vs Price
plt.figure(figsize=(12,6))
sns.scatterplot(x='GrLivArea', y='SalePrice', data=housing, alpha=0.4)
plt.title('Living Area vs Sale Price')
plt.savefig('housing_area_price.png')
plt.show()

# SKILL 15: Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(housing.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title('Missing Data in Housing Dataset')
plt.savefig('housing_missing.png')
plt.show()

# ----------- SKILL 16: SAVE -----------
housing.to_csv('housing_cleaned.csv', index=False)
print("✅ Housing analysis complete!")

# ----------- BONUS: Correlation Heatmap -----------
plt.figure(figsize=(12,8))
correlation = housing[['SalePrice', 'GrLivArea', 'TotalSF', 'HouseAge', 'YearBuilt']].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlations')
plt.savefig('housing_correlation.png')
plt.show()
