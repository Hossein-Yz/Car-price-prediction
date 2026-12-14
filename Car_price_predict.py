#region 1. Libraries
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump
#endregion

#region 2. Data Understanding
BASE_DIR = Path(__file__).resolve().parent
car_files = {
    '206': BASE_DIR / 'datasets' / 'divar_206.csv',
    '207': BASE_DIR / 'datasets' / 'divar_207.csv',
    'sportage': BASE_DIR / 'datasets' / 'divar_sportage.csv',
}
frames = []
for car, path in car_files.items():
    data = pd.read_csv(path).drop(columns=['Unnamed: 0'], errors='ignore')
    data['car_group'] = car
    frames.append(data)
    print(f'{car}: {len(data)} records')
df = pd.concat(frames, ignore_index=True)
print('\nMissing values before cleaning:\n', df.isna().sum())
print('Duplicates:', df.duplicated().sum())
#endregion

#region 3. Data Preparation
df = df.drop_duplicates().copy()
for col in ['model', 'color', 'gearbox']:
    values = df[col].astype('string').str.strip()
    values = values.replace('', pd.NA).fillna('Unknown')
    df[col] = values.astype(str)
for col in ['year', 'mileage', 'price']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['year', 'mileage', 'price'])
df = df[(df.price > 0) & (df.mileage >= 0) & (df.year > 0)].copy()
df['car_age'] = np.where(df.car_group == 'sportage', 2026 - df.year, 1405 - df.year)
df = df[df.car_age.between(0, 40)].copy()
df['mileage_1000'] = df.mileage / 1000

for car in car_files:
    belongs = (df.car_group == car).astype(int)
    df[f'age_{car}'] = df.car_age * belongs
    df[f'mileage_{car}'] = df.mileage_1000 * belongs
    df[f'logmile_{car}'] = np.log1p(df.mileage_1000) * belongs
    df[f'new_{car}'] = (df.mileage < 1000).astype(int) * belongs

categorical_features = ['car_group', 'model', 'color', 'gearbox']
numerical_features = ['car_age', 'mileage_1000']
for kind in ['age', 'mileage', 'logmile', 'new']:
    for car in car_files:
        numerical_features.append(f'{kind}_{car}')
features = categorical_features + numerical_features

# Keep the test split untouched while choosing features on a separate validation split.
trainval, test = train_test_split(df, test_size=0.20, random_state=42, stratify=df.car_group)
train, validation = train_test_split(trainval, test_size=0.25, random_state=42,
                                     stratify=trainval.car_group)

# These thresholds are provisional listing-quality rules, not proof of incorrect prices.
minimum_prices = {'206': 100_000_000, '207': 800_000_000, 'sportage': 0}
def clean_training_rows(data):
    minimum = data.car_group.map(minimum_prices)
    cleaned = data[data.price >= minimum].copy()
    print('Removed from training:', len(data) - len(cleaned))
    return cleaned

preprocessor = ColumnTransformer([
    ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ('numerical', StandardScaler(), numerical_features),
])
#endregion

#region 4. Modeling
# Features were selected on validation data; train the final model on train + validation.
train_clean = clean_training_rows(trainval)
model = Pipeline([
    ('preprocessing', preprocessor),
    ('linear_regression', LinearRegression()),
])
model.fit(train_clean[features], train_clean.price)
#endregion

#region 5. Evaluation
predictions = model.predict(test[features])

def show_metrics(label, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    print(f'{label:<10} | MAE: {mae:,.0f} | RMSE: {rmse:,.0f} | R2: {r2:.3f}')

print('\nFinal untouched test evaluation')
show_metrics('Overall', test.price, predictions)
for car in car_files:
    mask = (test.car_group == car).to_numpy()
    show_metrics(car, test.loc[mask, 'price'], predictions[mask])

# Inspect largest 207 errors rather than deleting test rows.
mask_207 = (test.car_group == '207').to_numpy()
errors_207 = test.loc[mask_207, ['model', 'year', 'mileage', 'price']].copy()
errors_207['predicted_price'] = predictions[mask_207]
errors_207['absolute_error'] = abs(errors_207.price - errors_207.predicted_price)
errors_207.sort_values('absolute_error', ascending=False).to_csv(
    BASE_DIR / '207_largest_errors.csv', index=False, encoding='utf-8-sig')

plt.figure(figsize=(8, 6))
for car in car_files:
    mask = (test.car_group == car).to_numpy()
    plt.scatter(test.loc[mask, 'price'], predictions[mask], alpha=0.5, label=car)
limits = [min(test.price.min(), predictions.min()), max(test.price.max(), predictions.max())]
plt.plot(limits, limits, 'r--', label='Perfect prediction')
plt.xlabel('Actual price')
plt.ylabel('Predicted price')
plt.title('Actual vs Predicted')
plt.legend()
plt.tight_layout()
plt.savefig(BASE_DIR / 'actual_vs_predicted.png', dpi=150)
plt.close()
#endregion

#region 6. Deployment
dump({
    'model': model,
    'features': features,
    'persian_reference_year': 1405,
    'gregorian_reference_year': 2026,
    'minimum_prices_training_only': minimum_prices,
}, BASE_DIR / 'Car_Price_Prediction.joblib')
print('\nSaved model, chart and 207 error report.')
#endregion
