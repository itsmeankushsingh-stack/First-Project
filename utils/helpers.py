"""
Helper Utilities Module
General purpose helper functions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any


def format_currency(value: float, currency: str = '₹') -> str:
    """Format value as currency."""
    if pd.isna(value):
        return "N/A"
    
    if abs(value) >= 10000000:  # Crores
        return f"{currency} {value/10000000:.2f} Cr"
    elif abs(value) >= 100000:  # Lakhs
        return f"{currency} {value/100000:.2f} L"
    else:
        return f"{currency} {value:,.2f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage."""
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def safe_divide(numerator: float, denominator: float, default: float = 0) -> float:
    """Safely divide two numbers, returning default if division by zero."""
    if denominator == 0 or pd.isna(denominator):
        return default
    return numerator / denominator


def extract_ticker_from_screener_url(url: str) -> str:
    """Extract company ticker from Screener.in URL."""
    try:
        # URL format: https://www.screener.in/company/RELIANCE/
        parts = url.strip('/').split('/')
        for i, part in enumerate(parts):
            if part == 'company' and i + 1 < len(parts):
                return parts[i + 1]
        return ''
    except:
        return ''


def validate_screener_url(url: str) -> bool:
    """Validate if URL is a valid Screener.in URL."""
    if not url:
        return False
    return 'screener.in/company/' in url.lower()


def create_empty_financial_data() -> Dict[str, pd.DataFrame]:
    """Create empty financial data structure."""
    return {
        'income_statement': pd.DataFrame(),
        'balance_sheet': pd.DataFrame(),
        'cash_flow': pd.DataFrame(),
        'ratios': pd.DataFrame()
    }


def merge_financial_data(data1: Dict[str, pd.DataFrame], 
                         data2: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Merge two financial data dictionaries, preferring non-empty DataFrames."""
    result = {}
    
    for key in ['income_statement', 'balance_sheet', 'cash_flow', 'ratios']:
        df1 = data1.get(key, pd.DataFrame())
        df2 = data2.get(key, pd.DataFrame())
        
        if not df1.empty:
            result[key] = df1
        elif not df2.empty:
            result[key] = df2
        else:
            result[key] = pd.DataFrame()
    
    return result


def calculate_cagr(start_value: float, end_value: float, periods: int) -> float:
    """Calculate Compound Annual Growth Rate."""
    if start_value <= 0 or periods <= 0:
        return 0
    
    return ((end_value / start_value) ** (1 / periods)) - 1


def get_dataframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Get summary statistics for a DataFrame."""
    if df.empty:
        return {'rows': 0, 'columns': 0, 'empty': True}
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    return {
        'rows': len(df),
        'columns': len(df.columns),
        'empty': False,
        'numeric_columns': len(numeric_cols),
        'null_count': df.isnull().sum().sum(),
        'column_names': list(df.columns)
    }


def round_nested_dict(d: Dict, decimals: int = 2) -> Dict:
    """Recursively round all float values in a nested dictionary."""
    if isinstance(d, dict):
        return {k: round_nested_dict(v, decimals) for k, v in d.items()}
    elif isinstance(d, list):
        return [round_nested_dict(item, decimals) for item in d]
    elif isinstance(d, float):
        return round(d, decimals)
    else:
        return d


def convert_to_json_serializable(obj: Any) -> Any:
    """Convert object to JSON serializable format."""
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    elif isinstance(obj, pd.Series):
        return obj.to_list()
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif pd.isna(obj):
        return None
    else:
        return obj


def generate_color_scale(value: float, thresholds: Dict[str, float]) -> str:
    """Generate color based on value and thresholds."""
    for threshold, color in sorted(thresholds.items(), reverse=True):
        if value >= threshold:
            return color
    return 'gray'


def create_valuation_indicator(intrinsic_value: float, current_price: float) -> Dict[str, Any]:
    """Create valuation indicator with color and text."""
    if current_price <= 0:
        return {
            'text': 'Price unavailable',
            'color': 'gray',
            'signal': 'neutral'
        }
    
    margin_of_safety = ((intrinsic_value - current_price) / current_price) * 100
    
    if margin_of_safety > 30:
        return {
            'text': f'Strong Buy ({margin_of_safety:.1f}% undervalued)',
            'color': 'darkgreen',
            'signal': 'bullish'
        }
    elif margin_of_safety > 15:
        return {
            'text': f'Buy ({margin_of_safety:.1f}% undervalued)',
            'color': 'green',
            'signal': 'bullish'
        }
    elif margin_of_safety > -15:
        return {
            'text': f'Hold ({margin_of_safety:.1f}% fair value)',
            'color': 'orange',
            'signal': 'neutral'
        }
    elif margin_of_safety > -30:
        return {
            'text': f'Sell ({abs(margin_of_safety):.1f}% overvalued)',
            'color': 'red',
            'signal': 'bearish'
        }
    else:
        return {
            'text': f'Strong Sell ({abs(margin_of_safety):.1f}% overvalued)',
            'color': 'darkred',
            'signal': 'bearish'
        }
