"""
Financial Analysis Module
Provides ratio analysis, common size statements, and financial metrics calculation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional


def calculate_common_size_income(df: pd.DataFrame, revenue_col_name: str = 'Revenue') -> pd.DataFrame:
    """
    Convert income statement to common size (% of Revenue).
    
    Args:
        df: Income statement DataFrame
        revenue_col_name: Name of the revenue row
        
    Returns:
        Common size income statement (% of revenue)
    """
    if df.empty:
        return pd.DataFrame()
    
    df_cs = df.copy()
    
    # Find revenue row
    revenue_row = df[df.iloc[:, 0].str.lower().str.contains(revenue_col_name.lower())]
    
    if revenue_row.empty:
        return pd.DataFrame()
    
    # Get revenue values for each year
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    revenue_values = revenue_row[numeric_cols].iloc[0]
    
    # Calculate % of revenue for each row
    for col in numeric_cols:
        if revenue_values[col] != 0:
            df_cs[col] = (df[col] / revenue_values[col] * 100).round(2)
        else:
            df_cs[col] = np.nan
    
    return df_cs


def calculate_common_size_balance(df: pd.DataFrame, 
                                   total_assets_name: str = 'Total Assets') -> pd.DataFrame:
    """
    Convert balance sheet to common size (% of Total Assets).
    
    Args:
        df: Balance sheet DataFrame
        total_assets_name: Name of the total assets row
        
    Returns:
        Common size balance sheet (% of total assets)
    """
    if df.empty:
        return pd.DataFrame()
    
    df_cs = df.copy()
    
    # Find total assets row
    assets_row = df[df.iloc[:, 0].str.lower().str.contains(total_assets_name.lower())]
    
    if assets_row.empty:
        return pd.DataFrame()
    
    # Get total assets values for each year
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    assets_values = assets_row[numeric_cols].iloc[0]
    
    # Calculate % of total assets for each row
    for col in numeric_cols:
        if assets_values[col] != 0:
            df_cs[col] = (df[col] / assets_values[col] * 100).round(2)
        else:
            df_cs[col] = np.nan
    
    return df_cs


def calculate_profitability_ratios(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate profitability ratios from financial statements.
    
    Args:
        data: Dictionary containing income_statement, balance_sheet, cash_flow
        
    Returns:
        Dictionary of profitability ratios
    """
    ratios = {}
    
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if income.empty or balance.empty:
        return ratios
    
    # Get latest values
    numeric_cols_income = income.select_dtypes(include=[np.number]).columns
    numeric_cols_balance = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_income) == 0 or len(numeric_cols_balance) == 0:
        return ratios
    
    latest_income_col = numeric_cols_income[-1]
    latest_balance_col = numeric_cols_balance[-1]
    
    # Extract key metrics
    def get_value(df, keyword, col):
        row = df[df.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            val = row[col].values[0]
            try:
                return float(val)
            except:
                return None
        return None
    
    revenue = get_value(income, 'revenue', latest_income_col)
    net_profit = get_value(income, 'net profit', latest_income_col)
    ebitda = get_value(income, 'ebitda', latest_income_col)
    operating_profit = get_value(income, 'operating', latest_income_col)
    
    total_assets = get_value(balance, 'total assets', latest_balance_col)
    total_equity = get_value(balance, 'total equity', latest_balance_col)
    
    # Calculate ratios
    if revenue and revenue > 0:
        ratios['Gross Margin (%)'] = round(((revenue - get_value(income, 'cost', latest_income_col) or 0) / revenue * 100), 2) if get_value(income, 'cost', latest_income_col) else None
        ratios['EBITDA Margin (%)'] = round(ebitda / revenue * 100, 2) if ebitda else None
        ratios['Operating Margin (%)'] = round(operating_profit / revenue * 100, 2) if operating_profit else None
        ratios['Net Profit Margin (%)'] = round(net_profit / revenue * 100, 2) if net_profit else None
    
    if total_assets and total_assets > 0:
        ratios['ROA (%)'] = round(net_profit / total_assets * 100, 2) if net_profit else None
    
    if total_equity and total_equity > 0:
        ratios['ROE (%)'] = round(net_profit / total_equity * 100, 2) if net_profit else None
    
    # ROCE (Return on Capital Employed)
    long_term_debt = get_value(balance, 'long-term debt', latest_balance_col) or 0
    capital_employed = (total_equity or 0) + long_term_debt
    if capital_employed > 0 and operating_profit:
        ratios['ROCE (%)'] = round(operating_profit / capital_employed * 100, 2)
    
    return {k: v for k, v in ratios.items() if v is not None}


def calculate_liquidity_ratios(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate liquidity ratios from balance sheet.
    
    Args:
        data: Dictionary containing balance_sheet
        
    Returns:
        Dictionary of liquidity ratios
    """
    ratios = {}
    
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if balance.empty:
        return ratios
    
    numeric_cols = balance.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return ratios
    
    latest_col = numeric_cols[-1]
    
    def get_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            val = row[latest_col].values[0]
            try:
                return float(val)
            except:
                return None
        return None
    
    current_assets = get_value('current assets')
    current_liabilities = get_value('current liabilities')
    inventory = get_value('inventory') or get_value('stock') or 0
    
    if current_liabilities and current_liabilities > 0:
        ratios['Current Ratio'] = round(current_assets / current_liabilities, 2) if current_assets else None
        ratios['Quick Ratio'] = round((current_assets - inventory) / current_liabilities, 2) if current_assets else None
    
    return {k: v for k, v in ratios.items() if v is not None}


def calculate_leverage_ratios(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate leverage/solvency ratios.
    
    Args:
        data: Dictionary containing balance_sheet and income_statement
        
    Returns:
        Dictionary of leverage ratios
    """
    ratios = {}
    
    balance = data.get('balance_sheet', pd.DataFrame())
    income = data.get('income_statement', pd.DataFrame())
    
    if balance.empty:
        return ratios
    
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    if len(numeric_cols_b) == 0:
        return ratios
    
    latest_col_b = numeric_cols_b[-1]
    
    def get_balance_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            val = row[latest_col_b].values[0]
            try:
                return float(val)
            except:
                return None
        return None
    
    total_debt = (get_balance_value('long-term debt') or 0) + (get_balance_value('short-term debt') or 0)
    total_equity = get_balance_value('total equity') or get_balance_value('equity') or 0
    total_assets = get_balance_value('total assets') or 0
    
    ratios['Debt/Equity'] = round(total_debt / total_equity, 2) if total_equity and total_equity > 0 else None
    ratios['Debt/Assets'] = round(total_debt / total_assets, 2) if total_assets and total_assets > 0 else None
    ratios['Equity Multiplier'] = round(total_assets / total_equity, 2) if total_equity and total_equity > 0 else None
    
    # Interest Coverage Ratio
    if not income.empty:
        numeric_cols_i = income.select_dtypes(include=[np.number]).columns
        if len(numeric_cols_i) > 0:
            latest_col_i = numeric_cols_i[-1]
            
            def get_income_value(keyword):
                row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
                if not row.empty:
                    val = row[latest_col_i].values[0]
                    try:
                        return float(val)
                    except:
                        return None
                return None
            
            ebit = get_income_value('profit before tax') or 0
            interest = get_income_value('interest') or 0
            
            if interest and interest > 0:
                ratios['Interest Coverage'] = round(ebit / interest, 2)
    
    return {k: v for k, v in ratios.items() if v is not None}


def calculate_efficiency_ratios(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate efficiency/activity ratios.
    
    Args:
        data: Dictionary containing income_statement and balance_sheet
        
    Returns:
        Dictionary of efficiency ratios
    """
    ratios = {}
    
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if income.empty or balance.empty:
        return ratios
    
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        return ratios
    
    latest_col_i = numeric_cols_i[-1]
    latest_col_b = numeric_cols_b[-1]
    
    def get_income_value(keyword):
        row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            val = row[latest_col_i].values[0]
            try:
                return float(val)
            except:
                return None
        return None
    
    def get_balance_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            val = row[latest_col_b].values[0]
            try:
                return float(val)
            except:
                return None
        return None
    
    revenue = get_income_value('revenue') or 0
    total_assets = get_balance_value('total assets') or 0
    inventory = get_balance_value('inventory') or get_balance_value('stock') or 0
    receivables = get_balance_value('receivables') or get_balance_value('debtors') or 0
    
    if total_assets and total_assets > 0:
        ratios['Asset Turnover'] = round(revenue / total_assets, 2)
    
    if inventory and inventory > 0:
        cogs = get_income_value('cost') or revenue * 0.7  # Estimate if not available
        ratios['Inventory Turnover'] = round(cogs / inventory, 2)
    
    if receivables and receivables > 0:
        ratios['Receivables Turnover'] = round(revenue / receivables, 2)
        ratios['Days Sales Outstanding'] = round(365 / (revenue / receivables), 0)
    
    return {k: v for k, v in ratios.items() if v is not None}


def comprehensive_ratio_analysis(data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    """
    Perform comprehensive ratio analysis.
    
    Args:
        data: Dictionary containing all financial statements
        
    Returns:
        Dictionary with all ratio categories
    """
    return {
        'Profitability': calculate_profitability_ratios(data),
        'Liquidity': calculate_liquidity_ratios(data),
        'Leverage': calculate_leverage_ratios(data),
        'Efficiency': calculate_efficiency_ratios(data)
    }


def create_ratio_summary_table(ratios: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Create a summary table of all ratios.
    
    Args:
        ratios: Dictionary of ratio categories and values
        
    Returns:
        Formatted DataFrame with all ratios
    """
    rows = []
    
    for category, ratio_dict in ratios.items():
        for ratio_name, value in ratio_dict.items():
            rows.append({
                'Category': category,
                'Ratio': ratio_name,
                'Value': value
            })
    
    return pd.DataFrame(rows)
