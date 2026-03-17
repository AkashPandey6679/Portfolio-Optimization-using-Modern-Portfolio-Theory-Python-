import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from scipy.optimize import minimize

# Define the list of stocks in the portfolio
stocks = {'ICICIBANK.NS',
          'BHARATFORG.NS',
          'ASIANPAINT.NS',
          'SUZLON.NS',
          'EICHERMOT.NS'}

# Fetch historical stock data
data = yf.download(stocks, start='2020-01-01', end='2024-01-01')['Close']
print(data.head)


#calculate daily returns
returns = data.pct_change()
print("\nDaily Returns:\n", returns.head())


#calculate mean returns and covariance matrix
mean_returns = returns.mean()
cov_matrix = returns.cov()

print("\nMean Returns:\n", mean_returns)
print("\nCovariance Matrix:\n", cov_matrix)


#Generate Random Portfolios
num_portfolios = 10000
results = np.zeros((3, num_portfolios))
weights_record = []
for i in range(num_portfolios):
    weights = np.random.random(len(stocks))
    weights /= np.sum(weights)
    weights_record.append(weights)
    
    portfolio_return = np.sum(mean_returns * weights) * 252
    portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
    sharpe_ratio = portfolio_return / portfolio_std

    results[0,i] = portfolio_std
    results[1,i] = portfolio_return 
    results[2,i] = sharpe_ratio


#Convert Results to DataFrame
portfolio_data = pd.DataFrame(results.T, columns=['Risk', 'Return', 'Sharpe Ratio'])

print ("\nPortfolio Data:\n") 
print(portfolio_data.head())


#Find the portfolio with the maximum Sharpe Ratio
max_sharpe = portfolio_data.iloc[portfolio_data['Sharpe Ratio'].idxmax()]
print("\nOptimal Portfolio:\n", max_sharpe)

#Plotting the Efficient Frontier
plt.figure(figsize=(10, 6))
plt.scatter(portfolio_data['Risk'], portfolio_data['Return'], c=portfolio_data['Sharpe Ratio'], cmap='viridis')
plt.colorbar(label='Sharpe Ratio')
plt.xlabel("Risk (standard deviation)")
plt.ylabel("Expected Return")
plt.title("Efficient Frontier")

plt.show()


#Find Optimal Portfolio Weights
max_index = portfolio_data['Sharpe Ratio'].idxmax()
optimal_weights = weights_record[max_index]
print("\nOptimal Portfolio Weights:\n")
for stock, weight in zip(stocks, optimal_weights):
    print(stock, round(weight * 100, 2), "%")

#Plot Portfolio Allocation Pie Chart
plt.figure(figsize=(8, 8))
plt.pie(optimal_weights, labels=stocks, autopct='%1.1f%%')
plt.title("Optimal Portfolio Allocation")
plt.show()


plt.scatter(
    portfolio_data['Risk'],
    portfolio_data['Return'],
    c=portfolio_data['Sharpe Ratio'],
    cmap='viridis'
)
plt.scatter(
    max_sharpe['Risk'],
    max_sharpe['Return'],
    color='red',
    s=200,
    label='Optimal Portfolio'
)

plt.legend()

