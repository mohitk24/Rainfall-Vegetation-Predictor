# %% Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import pearsonr
from scipy.optimize import curve_fit
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import KFold, cross_val_score, cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.base import clone
import joblib

# %% Loading datasets
df_rainfall = pd.read_csv(r"C:\Users\mohit\Projects\Rainfall-NDVI\Rainfall.csv", header=None)
df_vegetation = pd.read_csv(r"C:\Users\mohit\Projects\Rainfall-NDVI\Vegetation.csv", header=None)

# %% Displaying rainfall dataset
df_rainfall.head()

# %% Displaying vegetation dataset
df_vegetation.head()

# %% Function to format column names
def new_column(df):

  header_row = df.iloc[0]
  new_cols = []

  for i in range(len(df.columns)):
    if i == 0:
      new_cols.append('District')
    else:
      parts = header_row.iloc[i].split('-')
      month = parts[0].upper()
      year = '20' + parts[1]
      new_cols.append(f'{month}_{year}')

  df_new = df.iloc[1:].copy()
  df_new.columns = new_cols

  return df_new.reset_index(drop=True)

df_new_rainfall = new_column(df_rainfall)
df_new_vegetation = new_column(df_vegetation)

# %% Displaying cleaned rainfall dataset
df_new_rainfall.head()

# %% Removing columns with missing values
df_new_vegetation = df_new_vegetation.dropna(axis=1, how='all')

# %% Displaying cleaned vegetation dataset
df_new_vegetation.head()

# %% Time-series plot
def plot_time_series(title, ylabel, df):

  district_names = df['District'].tolist()
  dates = pd.to_datetime(df.columns[1:], format='%b_%Y')

  n_cols = 5
  n_rows = int(np.ceil(len(district_names) / n_cols))
  fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 3.4 * n_rows), sharex=True)

  axes = axes.flatten()

  for i, district_name in enumerate(district_names):
    y_values = df.iloc[i, 1:].values.astype(float)

    axes[i].plot(dates, y_values, linewidth=1, marker='o', markersize=2)
    axes[i].set_title(district_name, fontsize=10, fontweight='bold')
    axes[i].grid(True, alpha=0.5)
    axes[i].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[i].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

  for ax in axes[len(district_names):]:
    ax.axis('off')

  fig.text(0.5, 0.01, 'Year', ha='center', fontsize=14)
  fig.text(0.01, 0.5, ylabel, va='center', rotation='vertical', fontsize=14)
  fig.suptitle(title, fontsize=20, y=1.02)
  plt.tight_layout(rect=[0.02, 0.03, 1, 0.98])
  plt.show()

# %% Time-series plot for  rainfall data
plot_time_series("Monthly Rainfall per District (2000–2014)", "Rainfall (mm)", df_new_rainfall)

# %% Time-series plot for vegetation data
plot_time_series("Monthly Vegetation Index per District (2000–2014)", "Vegetation index", df_new_vegetation)

# %% Map month names to numbers
month_map = {'JAN':1, 'FEB':2, 'MAR':3, 'APR':4, 'MAY':5, 'JUN':6, 'JUL':7, 'AUG':8, 'SEP':9, 'OCT':10, 'NOV':11, 'DEC':12}

# Calculate monthly statistics
def monthly_stats(df):

  df_T = df.set_index('District').T.apply(pd.to_numeric, errors='coerce')
  df_T['month'] = [month_map[col.split('_')[0]] for col in df_T.index]
  grouped = df_T.groupby('month')

  stats_df = pd.DataFrame({
      'Mean':   grouped.mean().mean(axis=1),
      'Median': grouped.median().median(axis=1),
      'Min':    grouped.min().min(axis=1),
      'Max':    grouped.max().max(axis=1)
  })

  # Replace numeric month index with month name labels
  month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
  stats_df.index = month_names
  stats_df.index.name = 'Month'

  return stats_df

# Plot the calculated statistics
def plot_stats(stats, title, ylabel):
  plt.figure(figsize=(10, 5))
  colors = {'Mean': 'black', 'Median': 'blue', 'Min': 'green', 'Max': 'red'}
  for col, values in stats.items():
    plt.plot(range(1, 13), stats[col], label=col, color=colors[col])

  plt.xticks(range(1, 13), ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
  plt.title(title)
  plt.ylabel(ylabel)
  plt.legend()
  plt.show()

# %% Printing stats for rainfall
rain_stats = monthly_stats(df_new_rainfall)
rain_stats

# %% Display rainfall statistics
plot_stats(rain_stats, "Rainfall Statistics by Month of Year (2000-2014)", "Rainfall (mm)")

# %% Printing stats for vegetation
vegidx_stats = monthly_stats(df_new_vegetation)
vegidx_stats

# %% Display vegetation statistics
plot_stats(vegidx_stats, "Vegetation Index Statistics by Month of Year (2000-2014)", "Vegetation index")

# %% Listing district indices
district_idx = df_new_rainfall.index

# Empty lists for correlation results and distances
correlations = []
distances = []

for i in range(len(district_idx)):
  for j in range(i + 1, len(district_idx)):

    row_i = df_new_rainfall.iloc[i, 1:].astype(float)
    row_j = df_new_rainfall.iloc[j, 1:].astype(float)

    corr, _ = pearsonr(row_i, row_j)
    correlations.append(corr)

    dist = np.abs(i - j)*10
    distances.append(dist)

# Converting to numpy arrays
correlations = np.array(correlations)
distances = np.array(distances)

# Decay function
def exp_decay(d, C0, a):
    return C0 * np.exp(-a * d)

# Optimizing parameters for curve fitting
popt, _ = curve_fit(exp_decay, distances, correlations, p0=(1, 0.1))
C0, a = popt

plt.figure(figsize=(10, 6))
plt.scatter(distances, correlations, alpha=0.6, label='Data')
d_fit = np.linspace(distances.min(), distances.max(), 200)
plt.plot(d_fit, exp_decay(d_fit, *popt), 'r-', linewidth=2, label='Curve')
plt.xlabel('Distance (km)')
plt.ylabel('Correlation Coefficient')
plt.title('Correlation vs Distance with Exponential Fit')
plt.grid(True, alpha=0.5)
plt.legend()
plt.show()

print(f'C0 = {C0:.4f}, a = {a:.4f}')

# %% Selecting common time periods in both datasets
common_time_periods = df_new_rainfall.columns.intersection(df_new_vegetation.columns)

# Excluding the 'District' column
common_time_periods = [col for col in common_time_periods if col != 'District']

# Setting 'District' as the index for both datasets
rainfall_indexed = df_new_rainfall.set_index('District')
vegetation_indexed = df_new_vegetation.set_index('District')

# Filtering to include common time periods
df_rain_aligned = rainfall_indexed[common_time_periods].astype(float)
df_veg_aligned = vegetation_indexed[common_time_periods].astype(float)

# %% Combining two colormaps
colors = plt.cm.tab20(np.linspace(0, 1, 20)).tolist() + plt.cm.tab20b(np.linspace(0, 1, 10)).tolist()

# Marker schemes
markers = ['o', 's', '^', 'v', 'D', 'P', 'X', 'h', '<', '>']

plt.figure(figsize=(12, 8))
for i, district in enumerate(df_rain_aligned.index):
  # Plotting rainfall against vegetation index
  plt.scatter(
      df_rain_aligned.loc[district],
      df_veg_aligned.loc[district],
      label=district,
      color=colors[i % len(colors)],
      marker=markers[i % len(markers)],
      s=20,
      alpha=0.7
    )
plt.xlabel('Rainfall (mm)')
plt.ylabel('Vegetation Index')
plt.title('Vegetation Index vs Rainfall')
plt.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=8, ncol=2)
plt.tight_layout()
plt.show()

# %% Optimal rainfall delay

k_max = 12

k_correlations = {}

for k in range(k_max + 1):

  corr_vals_k = []

  for district in df_rain_aligned.index:
    rain_series = df_rain_aligned.loc[district].iloc[:len(df_rain_aligned.columns) - k].values
    veg_series = df_veg_aligned.loc[district].iloc[k:].values

    corr, _ = pearsonr(rain_series, veg_series)
    corr_vals_k.append(corr)

  k_correlations[k] = np.mean(corr_vals_k)

optimal_k = max(k_correlations, key=k_correlations.get)

plt.figure(figsize=(10, 6))
plt.plot(list(k_correlations.keys()), list(k_correlations.values()), 'bo-')
plt.xlabel('Delay k (months)')
plt.ylabel('Average Correlation')
plt.title('Correlation: Rainfall Delay vs Vegetation Index')
plt.axvline(optimal_k, color='r', linestyle='-', label=f'Optimal k={optimal_k}')
plt.grid(True, alpha=0.5)
plt.legend()
plt.show()

print(f'Optimal delay is k = {optimal_k}')

# %% Optimal moving average window

max_n = 12

n_correlations = {}

for n in range(1, max_n+1):

  corr_vals_n = []

  for district in df_rain_aligned.index:

    rain_ma = df_rain_aligned.loc[district].rolling(window=n).mean().dropna()
    veg_series = df_veg_aligned.loc[district].iloc[n-1:].values
    
    corr, _ = pearsonr(rain_ma, veg_series)
    corr_vals_n.append(corr)

  n_correlations[n] = np.mean(corr_vals_n)

optimal_n = max(n_correlations, key=n_correlations.get)

plt.figure(figsize=(10, 6))
plt.plot(list(n_correlations.keys()), list(n_correlations.values()), 'bo-')
plt.xlabel('Moving Average Window n (months)')
plt.ylabel('Average correlation')
plt.title('Correlation between moving average rainfall window vs vegetation index')
plt.axvline(optimal_n, color='r', linestyle='-', label=f'Optimal n={optimal_n}')
plt.grid(True, alpha=0.5)
plt.legend()
plt.show()

print(f'Optimal moving average window is n = {optimal_n}')

# %% Compare model

features = ['Rainfall', 'Delayed Rainfall', 'SMA Rainfall']

orders = {'Linear': 1, 'Quadratic': 2, 'Cubic': 3}

r2_rows, adj_r2_rows, rmse_rows = [], [], []

for f in features:

  r2_data, adj_r2_data, rmse_data = {'Variable': f}, {'Variable': f}, {'Variable': f}

  for model_name, degree in orders.items():

    r2_vals, adj_r2_vals, rmse_vals = [], [], []

    for district in df_rain_aligned.index:
      if f == 'Rainfall':
        x, y = df_rain_aligned.loc[district].values, df_veg_aligned.loc[district].values

      elif f == 'Delayed Rainfall':
        x = df_rain_aligned.loc[district].iloc[:len(df_rain_aligned.columns) - optimal_k].values
        y = df_veg_aligned.loc[district].iloc[optimal_k:].values

      else:
        x = df_rain_aligned.loc[district].rolling(window=optimal_n).mean().dropna().values
        y = df_veg_aligned.loc[district].iloc[optimal_n-1:].values

      model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
      model.fit(x.reshape(-1, 1), y)
      preds = model.predict(x.reshape(-1, 1))

      r2 = r2_score(y, preds)
      adj_r2 = 1 - (1 - r2) * (len(y) - 1) / (len(y) - degree - 1)
      rmse = np.sqrt(mean_squared_error(y, preds))
      r2_vals.append(r2); adj_r2_vals.append(adj_r2); rmse_vals.append(rmse)

    r2_data[model_name], adj_r2_data[model_name], rmse_data[model_name] = np.mean(r2_vals), np.mean(adj_r2_vals), np.mean(rmse_vals)

  r2_rows.append(r2_data); adj_r2_rows.append(adj_r2_data); rmse_rows.append(rmse_data)

# %% R-squared metrics table
print('R-squared table')
pd.DataFrame(r2_rows)

# %% Adjusted R-squared metrics table
print('Adjusted R-squared table')
pd.DataFrame(adj_r2_rows)

# %% RMSE metrics table
print('RMSE table')
pd.DataFrame(rmse_rows)

# %% Cross-validation

features = ['Delayed SMA', 'Delayed Rainfall', 'SMA Rainfall', 'Rainfall']

kf = KFold(n_splits=5, shuffle=True, random_state=42)

r2_cv, adj_r2_cv, rmse_cv = [], [], []

for f in features:

  r2_row, adj_r2_row, rmse_row = {'Variable': f}, {'Variable': f}, {'Variable': f}

  for m_name, deg in orders.items():

    r2_vals, adj_r2_vals, rmse_vals = [], [], []

    for district in df_rain_aligned.index:

      if f == 'Delayed SMA':
        x = df_rain_aligned.loc[district].rolling(window=optimal_n).mean().shift(optimal_k).dropna().values
        y = df_veg_aligned.loc[district].iloc[optimal_n + optimal_k - 1:].values

      elif f == 'Delayed Rainfall':
        x = df_rain_aligned.loc[district].iloc[:len(df_rain_aligned.columns) - optimal_k].values
        y = df_veg_aligned.loc[district].iloc[optimal_k:].values

      elif f == 'SMA Rainfall':
        x = df_rain_aligned.loc[district].rolling(window=optimal_n).mean().dropna().values
        y = df_veg_aligned.loc[district].iloc[optimal_n-1:].values

      else:
        x, y = df_rain_aligned.loc[district].values, df_veg_aligned.loc[district].values

      model = make_pipeline(PolynomialFeatures(deg), LinearRegression())
      cv_results = cross_validate(model, x.reshape(-1, 1), y, cv=kf, scoring=('r2', 'neg_root_mean_squared_error'))

      r2 = np.mean(cv_results['test_r2'])
      rmse = np.mean(-cv_results['test_neg_root_mean_squared_error'])
      adj_r2 = 1 - (1-r2)*(len(y)-1)/(len(y)-deg-1)
      r2_vals.append(r2); adj_r2_vals.append(adj_r2); rmse_vals.append(rmse)

    r2_row[m_name], adj_r2_row[m_name], rmse_row[m_name] = np.mean(r2_vals), np.mean(adj_r2_vals), np.mean(rmse_vals)

  r2_cv.append(r2_row); adj_r2_cv.append(adj_r2_row); rmse_cv.append(rmse_row)

# %% R-squared metrics table
print('Cross-validated R-squared table')
pd.DataFrame(r2_cv)

# %% Adjusted R-squared metrics table
print('Cross-validated adjusted R-squared table')
pd.DataFrame(adj_r2_cv)

# %% RMSE metrics table
print('Cross-validated RMSE table')
pd.DataFrame(rmse_cv)

# %% Best model

df_r2_cv = pd.DataFrame(r2_cv)
df_r2_cv['Average_R-squared'] = df_r2_cv[['Linear', 'Quadratic', 'Cubic']].mean(axis=1)

best_feature_row = df_r2_cv.loc[df_r2_cv['Average_R-squared'].idxmax()]
best_feature_name = best_feature_row['Variable']

print('Cross-validation R-squared table:')
print(df_r2_cv[['Variable', 'Average_R-squared']])
print(f'\nThe best performing feature is: {best_feature_name}')

# %% Models list
model_configs = {
    'Linear': make_pipeline(PolynomialFeatures(1), LinearRegression()),
    'Quadratic': make_pipeline(PolynomialFeatures(2), LinearRegression()),
    'Cubic': make_pipeline(PolynomialFeatures(3), LinearRegression()),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'SVR': make_pipeline(StandardScaler(), SVR(kernel='rbf'))
}

# Empty list for storing results
results_list = []

for model_name, model_obj in model_configs.items():
  district_r2 = []
  district_rmse = []

  for district in df_rain_aligned.index:
    x = df_rain_aligned.loc[district].rolling(window=optimal_n).mean().dropna().values.reshape(-1, 1)
    y = df_veg_aligned.loc[district].iloc[optimal_n-1:].values

    cv_results = cross_validate(
        model_obj, x, y, cv=kf,
        scoring=('r2', 'neg_root_mean_squared_error')
        )

    district_r2.append(np.mean(cv_results['test_r2']))
    district_rmse.append(np.mean(-cv_results['test_neg_root_mean_squared_error']))

  results_list.append({
      'Model': model_name,
      'Mean R-squared': np.mean(district_r2),
      'Mean RMSE': np.mean(district_rmse)
      })

# %% Storing and printing average R-squared and average RMSE for best feature
df_model_comparison = pd.DataFrame(results_list)
print('Model performance comparison using SMA Rainfall:')
df_model_comparison

# %% Selecting the district with the highest R-squared for the Quadratic model
best_r2 = -np.inf
best_district = None

for district in df_rain_aligned.index:

    x = df_rain_aligned.loc[district].rolling(window=optimal_n).mean().dropna().values.reshape(-1, 1)
    y = df_veg_aligned.loc[district].iloc[optimal_n-1:].values

    model = make_pipeline(PolynomialFeatures(2), LinearRegression())
    model.fit(x, y)
    r2 = model.score(x, y)

    if r2 > best_r2:
        best_r2 = r2
        best_district = district

print(f'Representative District: {best_district} (R-squared: {best_r2:.4f})')

X_dist = df_rain_aligned.loc[best_district].rolling(window=optimal_n).mean().dropna().values.reshape(-1, 1)
y_dist = df_veg_aligned.loc[best_district].iloc[optimal_n-1:].values

quad_model = make_pipeline(PolynomialFeatures(2), LinearRegression())
quad_model.fit(X_dist, y_dist)

x_range = np.linspace(X_dist.min(), X_dist.max(), 100).reshape(-1, 1)

y_pred_curve = quad_model.predict(x_range)

plt.figure(figsize=(10, 6))
plt.scatter(X_dist, y_dist, color='blue', alpha=0.6, label='Actual Data (SMA)')
plt.plot(x_range, y_pred_curve, color='red', linewidth=3, label='Quadratic Fit')
plt.xlabel('SMA rainfall (mm)')
plt.ylabel('Vegetation index')
plt.title(f'Vegetation index vs SMA rainfall ({best_district})')
plt.legend()
plt.grid(True, alpha=0.5)
plt.show()

# %% Save model
best_model_name = df_model_comparison.loc[df_model_comparison['Mean R-squared'].idxmax(), 'Model']

district_models, training_data, recent_rainfall, district_cv = {}, {}, {}, {}

for district in df_rain_aligned.index:
  rain = df_rain_aligned.loc[district]

  x = rain.rolling(window=optimal_n).mean().dropna().values.reshape(-1, 1)
  y = df_veg_aligned.loc[district].iloc[optimal_n-1:].values

  cv_res = cross_validate(clone(model_configs[best_model_name]), x, y, cv=kf,
                          scoring=('r2', 'neg_root_mean_squared_error'))
  district_cv[district] = {
      'cv_r2': float(np.mean(cv_res['test_r2'])),
      'cv_rmse': float(np.mean(-cv_res['test_neg_root_mean_squared_error']))
  }

  model = clone(model_configs[best_model_name])
  model.fit(x, y)
  district_models[district] = model

  training_data[district] = {'sma_rainfall': x.ravel().tolist(), 'vegetation_index': y.tolist()}
  recent_rainfall[district] = rain.iloc[-optimal_n:].tolist()

# Average and spread of monthly rainfall for each calendar month (Jan..Dec), per district
rain_all = df_new_rainfall.set_index('District').astype(float)
month_idx = [month_map[c.split('_')[0]] - 1 for c in rain_all.columns]   # 0 = Jan ... 11 = Dec
monthly_rain_mean, monthly_rain_std = {}, {}
for district in rain_all.index:
  by_month = rain_all.loc[district].groupby(month_idx)
  monthly_rain_mean[district] = by_month.mean().tolist()
  monthly_rain_std[district] = by_month.std().tolist()

model_bundle = {
    'model_name': best_model_name,
    'feature': 'SMA Rainfall',
    'window_months': int(optimal_n),
    'optimal_delay_months': int(optimal_k),
    'districts': list(df_rain_aligned.index),
    'models': district_models,
    'district_cv': district_cv,
    'training_data': training_data,
    'recent_rainfall': recent_rainfall,
    'last_observed_month': df_rain_aligned.columns[-1],
    'model_comparison': df_model_comparison.to_dict('records'),
    'monthly_rainfall_mean': monthly_rain_mean,
    'monthly_rainfall_std': monthly_rain_std,
    'sklearn_version': sklearn.__version__,
}

joblib.dump(model_bundle, 'model.joblib')