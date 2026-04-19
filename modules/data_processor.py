"""
Data Processing Module
Handles cleaning, structuring, and normalizing financial data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional


def clean_financial_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize a financial DataFrame.
    
    Args:
        df: Raw financial DataFrame
        
    Returns:
        Cleaned DataFrame with standardized format
    """
    if df.empty:
        return df
    
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    # Convert first column to string (usually contains metric names)
    if len(df_clean.columns) > 0:
        df_clean.iloc[:, 0] = df_clean.iloc[:, 0].astype(str)
    
    # Clean numeric columns
    for col in df_clean.columns[1:]:
        # Remove currency symbols, commas, and whitespace
        df_clean[col] = df_clean[col].astype(str).str.replace('[₹$,%,]', '', regex=True)
        df_clean[col] = df_clean[col].str.strip()
        
        # Handle empty strings and 'NA' values
        df_clean[col] = df_clean[col].replace(['', 'NA', 'N/A', '-'], np.nan)
        
        # Convert to numeric
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    
    return df_clean


def handle_missing_values(df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
    """
    Handle missing values in financial data.
    
    Args:
        df: DataFrame with potential missing values
        method: 'interpolate', 'ffill', 'bfill', or 'zero'
        
    Returns:
        DataFrame with handled missing values
    """
    if df.empty:
        return df
    
    df_filled = df.copy()
    
    # Only fill numeric columns
    numeric_cols = df_filled.select_dtypes(include=[np.number]).columns
    
    if method == 'interpolate':
        # Linear interpolation works well for financial time series
        df_filled[numeric_cols] = df_filled[numeric_cols].interpolate(method='linear')
    elif method == 'ffill':
        df_filled[numeric_cols] = df_filled[numeric_cols].fillna(method='ffill')
    elif method == 'bfill':
        df_filled[numeric_cols] = df_filled[numeric_cols].fillna(method='bfill')
    elif method == 'zero':
        df_filled[numeric_cols] = df_filled[numeric_cols].fillna(0)
    
    # Fill any remaining NaN at edges with nearest valid value
    df_filled[numeric_cols] = df_filled[numeric_cols].fillna(method='bfill').fillna(method='ffill')
    
    return df_filled


def normalize_financials(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Normalize all financial statements to consistent format.
    
    Args:
        data: Dictionary of financial DataFrames
        
    Returns:
        Normalized dictionary of DataFrames
    """
    normalized = {}
    
    for key, df in data.items():
        if not df.empty:
            # Clean the data
            df_clean = clean_financial_data(df)
            # Handle missing values
            df_normalized = handle_missing_values(df_clean)
            normalized[key] = df_normalized
        else:
            normalized[key] = df
    
    return normalized


def transpose_to_time_series(df: pd.DataFrame, metric_col: str = 'Metric') -> pd.DataFrame:
    """
    Transpose financial data from wide to long format for time series analysis.
    
    Args:
        df: Wide format DataFrame (metrics as rows, years as columns)
        metric_col: Name of the column containing metric names
        
    Returns:
        Long format DataFrame suitable for time series analysis
    """
    if df.empty:
        return df
    
    # Set metric column as index
    df_t = df.set_index(metric_col).T
    
    # Reset index to get years as a column
    df_t = df_t.reset_index()
    df_t = df_t.rename(columns={'index': 'Year'})
    
    return df_t


def extract_metric_value(df: pd.DataFrame, metric_name: str, year: str = None) -> Optional[float]:
    """
    Extract a specific metric value from a financial DataFrame.
    
    Args:
        df: Financial DataFrame
        metric_name: Name of the metric to extract
        year: Specific year (if None, returns most recent)
        
    Returns:
        Metric value or None if not found
    """
    if df.empty:
        return None
    
    # Find the row with the metric
    metric_row = df[df.iloc[:, 0].str.lower() == metric_name.lower()]
    
    if metric_row.empty:
        # Try partial match
        metric_row = df[df.iloc[:, 0].str.lower().str.contains(metric_name.lower())]
    
    if metric_row.empty:
        return None
    
    if year is None:
        # Get most recent year (last numeric column)
        numeric_cols = metric_row.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return metric_row[numeric_cols[-1]].values[0]
    else:
        # Check if year column exists
        if year in metric_row.columns:
            value = metric_row[year].values[0]
            try:
                return float(value)
            except (ValueError, TypeError):
                return None
    
    return None


def calculate_year_over_year_growth(df: pd.DataFrame, metric_col: str = 'Metric') -> pd.DataFrame:
    """
    Calculate year-over-year growth rates for all metrics.
    
    Args:
        df: Financial DataFrame in wide format
        metric_col: Name of the metric column
        
    Returns:
        DataFrame with growth rates
    """
    if df.empty or len(df.columns) < 3:
        return pd.DataFrame()
    
    df_growth = df.copy()
    numeric_cols = df_growth.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    
    # Calculate growth rates between consecutive years
    growth_data = {'Metric': df_growth[metric_col]}
    
    for i in range(1, len(numeric_cols)):
        prev_col = numeric_cols[i-1]
        curr_col = numeric_cols[i]
        growth_col = f"{curr_col}_Growth"
        
        df_growth[growth_col] = ((df_growth[curr_col] - df_growth[prev_col]) / 
                                  df_growth[prev_col].replace(0, np.nan) * 100)
    
    return df_growth


def structure_for_analysis(data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
    """
    Structure financial data for comprehensive analysis.
    
    Args:
        data: Dictionary of raw financial DataFrames
        
    Returns:
        Structured dictionary with processed data
    """
    # Normalize all data
    normalized = normalize_financials(data)
    
    structured = {
        'income_statement': normalized.get('income_statement', pd.DataFrame()),
        'balance_sheet': normalized.get('balance_sheet', pd.DataFrame()),
        'cash_flow': normalized.get('cash_flow', pd.DataFrame()),
        'ratios': normalized.get('ratios', pd.DataFrame()),
        'years': []
    }
    
    # Extract years from income statement
    if not structured['income_statement'].empty:
        # Years are typically in columns after the first one
        structured['years'] = [col for col in structured['income_statement'].columns[1:] 
                              if col.isdigit() or (len(col) == 4 and col[:4].isdigit())]
    
    return structured


def get_latest_values(df: pd.DataFrame, metric_col: str = 'Metric') -> Dict[str, float]:
    """
    Get the latest values for all metrics in a DataFrame.
    
    Args:
        df: Financial DataFrame
        metric_col: Name of the metric column
        
    Returns:
        Dictionary mapping metric names to their latest values
    """
    if df.empty:
        return {}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) == 0:
        return {}
    
    # Get the last numeric column (most recent)
    latest_col = numeric_cols[-1]
    
    result = {}
    for _, row in df.iterrows():
        metric_name = str(row.iloc[0])
        value = row[latest_col]
        if pd.notna(value):
            result[metric_name] = float(value)
    
    return result


def get_historical_series(df: pd.DataFrame, metric_name: str, 
                          metric_col: str = 'Metric') -> pd.Series:
    """
    Get historical time series for a specific metric.
    
    Args:
        df: Financial DataFrame
        metric_name: Name of the metric
        metric_col: Name of the metric column
        
    Returns:
        Pandas Series with years as index and values
    """
    if df.empty:
        return pd.Series()
    
    # Find the row
    metric_row = df[df.iloc[:, 0].str.lower() == metric_name.lower()]
    
    if metric_row.empty:
        return pd.Series()
    
    # Get numeric columns only
    numeric_cols = metric_row.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) == 0:
        return pd.Series()
    
    # Create series with column names as index
    series = metric_row[numeric_cols].iloc[0]
    series.index = numeric_cols
    
    return series
