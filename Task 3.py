import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from scipy.signal import periodogram

df = pd.read_csv('medical_clean.csv')
pd.set_option('display.max_columns', None)
print(df.head())

#data cleaning
    #line graph visualizing the time series
plt.figure(figsize=(10,6))
plt.plot(df['Day'], df['Revenue'])
plt.title('Daily Medical Revenue')
plt.xlabel('Day')
plt.ylabel('Revenue')
plt.grid(True)
plt.show()

    #time step formatting
print('\nLength of sequence:', len(df))
gaps = df['Day'].diff().dropna()
print('\nUnique time step differences:', gaps.unique())

    #stationarity test using ADF test
adf_result = adfuller((df['Revenue'])) #not stationary
#first differencing
#ts_diff1 = df['Revenue'].diff().dropna()
#adf_result = adfuller(ts_diff1) #stationary

print('\nADF Stat:', adf_result[0])
print('p-val:', adf_result[1])
print('Critical Values:')
for key, value in adf_result[4].items():
    print(f' {key}: {value}')

if adf_result[1] < 0.05:
    print('\nConclusion: Series is stationary')
else:
    print('\nConclusion: Series is not stationary')

    #train test split
train_size = int(len(df) * 0.8)
train = df['Revenue'].iloc[:train_size]
test = df['Revenue'].iloc[train_size:]

    #export cleaned dataset
df.to_csv('cleaned_medical.csv', index=False)
train.to_csv('train_data.csv', index=False)
test.to_csv('test_data.csv', index=False)

#Time Series Analysis
ts = df['Revenue']

    #trends
window = max(3, int(0.05 * len(ts)))
rolling_mean = ts.rolling(window=window, center=True).mean()
rolling_std = ts.rolling(window=window, center=True).std()

plt.figure(figsize=(10,6))
plt.plot(ts, label = 'Original')
plt.plot(rolling_mean, label = 'Rolling Mean', color = 'orange')
plt.fill_between(ts.index, rolling_mean - rolling_std, rolling_mean + rolling_std, color = 'orange', alpha = 0.3)
plt.title('Trend With Rolling Mean')
plt.xlabel('Day')
plt.ylabel('Revenue')
plt.legend()
plt.show()

    #autocorrelation function
    #ACF for q
plot_acf(ts.diff().dropna(), lags = 30)
plt.title('ACF')
plt.xlabel('Lag')
plt.show()
    #PACF for p
plot_pacf(ts.diff().dropna(), lags = 30, method = 'ywm')
plt.title('PACF')
plt.xlabel('Lag')
plt.show()

    #spectral density
f, Pxx = periodogram(ts.dropna(), scaling='spectrum')
plt.figure(figsize=(10,6))
plt.semilogy(f, Pxx)
plt.title('Spectral Density')
plt.xlabel('Frequency')
plt.ylabel('Power')
plt.show()

    #decomposition
period = 7
decomposition = seasonal_decompose(ts.dropna(), model = 'additive', period = period, extrapolate_trend= 'freq')
fig = decomposition.plot()
fig.suptitle('Decomposition of Time Series')
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()

    #confirmation of residuals
residuals = decomposition.resid.dropna()
plt.figure(figsize=(10,6))
plt.plot(residuals)
plt.title('Residuals')
plt.show()

    #ARIMA model
model = ARIMA(train, order = (1,1,2))
model_fit = model.fit()

print(model_fit.summary())

    #forecast on test set
forecast_result = model_fit.get_forecast(steps = len(test))

    #forecast results & confidence interval
forecast_mean = forecast_result.predicted_mean
forecast_conf = forecast_result.conf_int()

print('\nForecast:')
print(forecast_mean)

print('\nConfidence Interval:')
print(forecast_conf)

    #error metric
mae = mean_absolute_error(test, forecast_mean)
rmse = np.sqrt(mean_squared_error(test, forecast_mean))

print('MAE:', mae)
print('RMSE:', rmse)

    #visualization of the forecast of final model compared to test set
plt.figure(figsize=(10,6))
plt.plot(train.index, train, label = 'Train')
plt.plot(test.index, test, label = 'Test', color = 'purple')
plt.plot(test.index, forecast_mean, label = 'Forecast', color = 'red')
plt.fill_between(test.index,
                 forecast_conf.iloc[:,0],
                 forecast_conf.iloc[:,1],
                 color = 'pink', alpha = 0.3)

plt.title('ARIMA Forecast vs Test')
plt.xlabel('Day')
plt.ylabel('Revenue')
plt.annotate(
    'Assume forecast',
    xy=(test.index[0], forecast_mean.iloc[0]),
    xytext=(test.index[0], forecast_mean.iloc[0] + 20),
    arrowprops=dict(arrowstyle='->', color='black')
)
plt.legend()
plt.show()

#future forecast plot for 30 days
future_steps = 30
future_forecast = model_fit.get_forecast(steps = future_steps)
future_mean = future_forecast.predicted_mean
future_conf = future_forecast.conf_int()

last_idx = df.index[-1]
future_index = np.arange(last_idx, last_idx + 1 + future_steps)
future_mean_full = pd.concat([pd.Series([df['Revenue'].iloc[-1]]), future_mean])

future_index_CI = np.arange(last_idx + 1, last_idx + 1 + future_steps)
future_lower_CI = future_conf['lower Revenue']
future_upper_CI = future_conf['upper Revenue']

    #plot
plt.figure(figsize=(10,6))
plt.plot(df.index, df['Revenue'], label = 'Historical')
plt.plot(future_index, future_mean_full, label = 'Future Forecast', color = 'red')
plt.fill_between(future_index_CI,
                 future_lower_CI,
                 future_upper_CI,
                 color = 'pink', alpha = 0.3)

plt.title('Future Forecast with 95% CI')
plt.xlabel('Day')
plt.ylabel('Revenue')
plt.legend()
plt.show()
