"""
Beta Regression Module
Calculates stock beta through regression against market index.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from scipy import stats
import yfinance as yf


def fetch_stock_data(ticker: str, period: str = '5y') -> pd.DataFrame:
    """
    Fetch historical stock price data from Yahoo Finance.
    
    Args:
        ticker: Stock ticker symbol
        period: Time period for historical data
        
    Returns:
        DataFrame with OHLCV data
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            return pd.DataFrame()
        
        # Reset index to get Date as column
        df = df.reset_index()
        
        # Calculate daily returns
        df['Return'] = df['Close'].pct_change()
        
        return df
        
    except Exception as e:
        print(f"Error fetching stock data: {str(e)}")
        return pd.DataFrame()


def fetch_market_data(market_ticker: str = '^NSEI', period: str = '5y') -> pd.DataFrame:
    """
    Fetch market index data (default: NIFTY 50).
    
    Args:
        market_ticker: Market index ticker
        period: Time period for historical data
        
    Returns:
        DataFrame with index data
    """
    try:
        market = yf.Ticker(market_ticker)
        df = market.history(period=period)
        
        if df.empty:
            # Try S&P 500 as fallback
            market = yf.Ticker('^GSPC')
            df = market.history(period=period)
        
        if df.empty:
            return pd.DataFrame()
        
        df = df.reset_index()
        df['Market_Return'] = df['Close'].pct_change()
        
        return df
        
    except Exception as e:
        print(f"Error fetching market data: {str(e)}")
        return pd.DataFrame()


def calculate_beta(stock_returns: pd.Series, market_returns: pd.Series) -> Dict[str, float]:
    """
    Calculate beta using linear regression.
    
    Args:
        stock_returns: Series of stock returns
        market_returns: Series of market returns
        
    Returns:
        Dictionary with beta and related statistics
    """
    # Align the series by date
    aligned = pd.concat([stock_returns, market_returns], axis=1).dropna()
    
    if len(aligned) < 30:  # Need at least 30 observations
        return {
            'beta': 1.0,
            'alpha': 0.0,
            'r_squared': 0.0,
            'std_error': 0.0,
            'observations': len(aligned)
        }
    
    # Remove any remaining NaN values
    aligned = aligned.dropna()
    
    stock_ret = aligned.iloc[:, 0].values
    market_ret = aligned.iloc[:, 1].values
    
    # Perform linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(market_ret, stock_ret)
    
    return {
        'beta': round(slope, 4),
        'alpha': round(intercept, 6),
        'r_squared': round(r_value ** 2, 4),
        'std_error': round(std_err, 6),
        'p_value': round(p_value, 6),
        'observations': len(aligned),
        'correlation': round(r_value, 4)
    }


def get_beta_for_ticker(ticker: str, market_ticker: str = '^NSEI', 
                        period: str = '2y') -> Dict[str, any]:
    """
    Get beta for a specific stock ticker.
    
    Args:
        ticker: Stock ticker symbol
        market_ticker: Market index ticker
        period: Time period for calculation
        
    Returns:
        Dictionary with beta and supporting data
    """
    # Fetch stock and market data
    stock_df = fetch_stock_data(ticker, period)
    market_df = fetch_market_data(market_ticker, period)
    
    if stock_df.empty or market_df.empty:
        return {
            'beta': 1.0,
            'error': 'Could not fetch price data'
        }
    
    # Merge on date
    merged = pd.merge(stock_df[['Date', 'Return']], 
                      market_df[['Date', 'Market_Return']], 
                      on='Date', 
                      how='inner')
    
    if len(merged) < 30:
        return {
            'beta': 1.0,
            'error': 'Insufficient data points',
            'observations': len(merged)
        }
    
    # Calculate beta
    beta_stats = calculate_beta(merged['Return'], merged['Market_Return'])
    
    # Add additional metrics
    beta_stats['ticker'] = ticker
    beta_stats['market_index'] = market_ticker
    beta_stats['period'] = period
    
    # Calculate volatility
    beta_stats['stock_volatility'] = round(merged['Return'].std() * np.sqrt(252) * 100, 2)
    beta_stats['market_volatility'] = round(merged['Market_Return'].std() * np.sqrt(252) * 100, 2)
    
    return beta_stats


def calculate_adjusted_beta(raw_beta: float) -> float:
    """
    Calculate adjusted beta using Bloomberg adjustment.
    Adjusted Beta = 0.67 × Raw Beta + 0.33 × 1.0
    
    This accounts for the tendency of beta to revert to 1 over time.
    
    Args:
        raw_beta: Raw beta from regression
        
    Returns:
        Adjusted beta
    """
    return round(0.67 * raw_beta + 0.33, 4)


def get_industry_beta(ticker: str) -> float:
    """
    Get typical beta for the industry.
    
    Args:
        ticker: Stock ticker
        
    Returns:
        Industry average beta
    """
    # Simplified industry beta lookup
    # In production, this would use a proper industry classification
    industry_betas = {
        'Technology': 1.2,
        'Finance': 1.1,
        'Healthcare': 0.9,
        'Consumer': 0.8,
        'Energy': 1.3,
        'Utilities': 0.6,
        'Materials': 1.1,
        'Industrial': 1.0,
        'Telecom': 0.7,
        'Real Estate': 0.9
    }
    
    # Default to market beta
    return 1.0


def create_beta_analysis(ticker: str, market_ticker: str = '^NSEI') -> Dict[str, any]:
    """
    Create comprehensive beta analysis.
    
    Args:
        ticker: Stock ticker symbol
        market_ticker: Market index ticker
        
    Returns:
        Dictionary with complete beta analysis
    """
    # Get raw beta
    beta_data = get_beta_for_ticker(ticker, market_ticker)
    
    if 'error' in beta_data:
        return beta_data
    
    # Calculate adjusted beta
    raw_beta = beta_data['beta']
    adjusted_beta = calculate_adjusted_beta(raw_beta)
    
    # Get industry beta (simplified)
    industry_beta = get_industry_beta(ticker)
    
    return {
        'ticker': ticker,
        'raw_beta': raw_beta,
        'adjusted_beta': adjusted_beta,
        'industry_beta': industry_beta,
        'r_squared': beta_data.get('r_squared', 0),
        'correlation': beta_data.get('correlation', 0),
        'stock_volatility': beta_data.get('stock_volatility', 0),
        'market_volatility': beta_data.get('market_volatility', 0),
        'observations': beta_data.get('observations', 0),
        'interpretation': interpret_beta(adjusted_beta)
    }


def interpret_beta(beta: float) -> str:
    """
    Provide interpretation of beta value.
    
    Args:
        beta: Beta value
        
    Returns:
        Text interpretation
    """
    if beta > 1.5:
        return "High risk - Stock is significantly more volatile than the market"
    elif beta > 1.1:
        return "Above average risk - Stock is more volatile than the market"
    elif beta < 0.9:
        return "Below average risk - Stock is less volatile than the market"
    elif beta < 0.5:
        return "Low risk - Stock has low correlation with market movements"
    else:
        return "Average risk - Stock moves in line with the market"


def regression_summary(stock_returns: pd.Series, market_returns: pd.Series) -> str:
    """
    Generate text summary of regression analysis.
    
    Args:
        stock_returns: Stock return series
        market_returns: Market return series
        
    Returns:
        Text summary
    """
    stats_dict = calculate_beta(stock_returns, market_returns)
    
    summary = f"""
    Beta Analysis Summary:
    ---------------------
    Beta Coefficient: {stats_dict['beta']}
    Alpha (Daily): {stats_dict['alpha']}
    R-Squared: {stats_dict['r_squared']}
    Standard Error: {stats_dict['std_error']}
    Observations: {stats_dict['observations']}
    
    Interpretation: {interpret_beta(stats_dict['beta'])}
    """
    
    return summary.strip()
