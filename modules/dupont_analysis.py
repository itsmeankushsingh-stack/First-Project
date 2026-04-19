"""
DuPont Analysis Module
Decomposes ROE into its component parts.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def calculate_dupont_components(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate DuPont Analysis components.
    
    DuPont Formula: ROE = Net Profit Margin × Asset Turnover × Equity Multiplier
    
    Args:
        data: Dictionary containing income_statement and balance_sheet
        
    Returns:
        Dictionary with all DuPont components
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    result = {
        'net_profit_margin': 0,
        'asset_turnover': 0,
        'equity_multiplier': 0,
        'roe': 0,
        'roe_decomposition': {}
    }
    
    if income.empty or balance.empty:
        return result
    
    # Get latest values
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        return result
    
    latest_col_i = numeric_cols_i[-1]
    latest_col_b = numeric_cols_b[-1]
    
    def get_income_value(keyword):
        row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[latest_col_i].values[0])
            except:
                return 0
        return 0
    
    def get_balance_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[latest_col_b].values[0])
            except:
                return 0
        return 0
    
    # Extract key metrics
    revenue = get_income_value('revenue')
    net_profit = get_income_value('net profit')
    ebt = get_income_value('profit before tax') or (net_profit / 0.75)  # Estimate if not available
    ebit = get_income_value('ebitda') or (ebt + get_income_value('interest'))
    
    total_assets = get_balance_value('total assets')
    total_equity = get_balance_value('total equity')
    
    # Calculate components
    if revenue > 0:
        # 1. Net Profit Margin
        result['net_profit_margin'] = round(net_profit / revenue, 4)
        
        # Operating Margin (for extended DuPont)
        operating_profit = get_income_value('operating') or ebit
        result['operating_margin'] = round(operating_profit / revenue, 4) if operating_profit else 0
        
        # EBIT Margin
        result['ebit_margin'] = round(ebit / revenue, 4) if ebit else 0
        
        # Interest Burden
        result['interest_burden'] = round(ebt / ebit, 4) if ebit > 0 else 1.0
        
        # Tax Burden
        result['tax_burden'] = round(net_profit / ebt, 4) if ebt > 0 else 1.0
    
    if total_assets > 0:
        # 2. Asset Turnover
        result['asset_turnover'] = round(revenue / total_assets, 4)
    
    if total_equity > 0:
        # 3. Equity Multiplier
        result['equity_multiplier'] = round(total_assets / total_equity, 4)
    
    # Calculate ROE using DuPont formula
    result['roe'] = round(
        result['net_profit_margin'] * 
        result['asset_turnover'] * 
        result['equity_multiplier'], 
        4
    )
    
    # Also calculate direct ROE for comparison
    if total_equity > 0:
        result['roe_direct'] = round(net_profit / total_equity, 4)
    
    # Extended DuPont (5-component)
    result['roe_decomposition'] = {
        'Operating Margin': result.get('operating_margin', 0),
        'Asset Turnover': result['asset_turnover'],
        'Interest Burden': result.get('interest_burden', 1.0),
        'Tax Burden': result.get('tax_burden', 1.0),
        'Equity Multiplier': result['equity_multiplier']
    }
    
    # Convert to percentages for display
    result['net_profit_margin_pct'] = round(result['net_profit_margin'] * 100, 2)
    result['asset_turnover_x'] = round(result['asset_turnover'], 2)
    result['equity_multiplier_x'] = round(result['equity_multiplier'], 2)
    result['roe_pct'] = round(result['roe'] * 100, 2)
    
    return result


def five_stage_dupont(data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """
    Calculate 5-stage DuPont Analysis.
    
    ROE = (EBIT/Sales) × (Sales/Assets) × (EBT/EBIT) × (NI/EBT) × (Assets/Equity)
    
    Args:
        data: Dictionary containing financial statements
        
    Returns:
        Dictionary with 5-stage decomposition
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if income.empty or balance.empty:
        return {}
    
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        return {}
    
    latest_col_i = numeric_cols_i[-1]
    latest_col_b = numeric_cols_b[-1]
    
    def get_income_value(keyword):
        row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[latest_col_i].values[0])
            except:
                return 0
        return 0
    
    def get_balance_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[latest_col_b].values[0])
            except:
                return 0
        return 0
    
    # Extract metrics
    revenue = get_income_value('revenue')
    ebit = get_income_value('ebitda') or get_income_value('operating')
    ebt = get_income_value('profit before tax')
    net_profit = get_income_value('net profit')
    
    total_assets = get_balance_value('total assets')
    total_equity = get_balance_value('total equity')
    
    if any(v == 0 for v in [revenue, total_assets, total_equity]):
        return {}
    
    # 5 components
    components = {
        'Operating Margin (EBIT/Sales)': round(ebit / revenue, 4) if revenue > 0 else 0,
        'Asset Turnover (Sales/Assets)': round(revenue / total_assets, 4),
        'Interest Burden (EBT/EBIT)': round(ebt / ebit, 4) if ebit > 0 else 1.0,
        'Tax Burden (NI/EBT)': round(net_profit / ebt, 4) if ebt > 0 else 1.0,
        'Equity Multiplier (Assets/Equity)': round(total_assets / total_equity, 4)
    }
    
    # Calculate ROE
    roe = 1.0
    for value in components.values():
        roe *= value
    
    components['ROE'] = round(roe, 4)
    components['ROE (%)'] = round(roe * 100, 2)
    
    return components


def historical_dupont_analysis(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Calculate DuPont analysis for multiple years.
    
    Args:
        data: Dictionary containing financial statements
        
    Returns:
        DataFrame with historical DuPont components
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if income.empty or balance.empty:
        return pd.DataFrame()
    
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) < 2 or len(numeric_cols_b) < 2:
        return pd.DataFrame()
    
    results = []
    
    for col in numeric_cols_i:
        if col not in numeric_cols_b:
            continue
        
        year_data = {'Year': col}
        
        # Get values for this year
        def get_income_val(keyword):
            row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
            if not row.empty and col in row.columns:
                try:
                    return float(row[col].values[0])
                except:
                    return 0
            return 0
        
        def get_balance_val(keyword):
            row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
            if not row.empty and col in row.columns:
                try:
                    return float(row[col].values[0])
                except:
                    return 0
            return 0
        
        revenue = get_income_val('revenue')
        net_profit = get_income_val('net profit')
        total_assets = get_balance_val('total assets')
        total_equity = get_balance_val('total equity')
        
        if revenue > 0:
            year_data['Net Profit Margin'] = round(net_profit / revenue * 100, 2)
        
        if total_assets > 0:
            year_data['Asset Turnover'] = round(revenue / total_assets, 2)
        
        if total_equity > 0:
            year_data['Equity Multiplier'] = round(total_assets / total_equity, 2)
            year_data['ROE (%)'] = round(net_profit / total_equity * 100, 2)
        
        results.append(year_data)
    
    return pd.DataFrame(results)


def dupont_summary(components: Dict[str, float]) -> str:
    """
    Generate text summary of DuPont analysis.
    
    Args:
        components: DuPont components dictionary
        
    Returns:
        Text summary
    """
    if not components:
        return "Insufficient data for DuPont analysis."
    
    summary = "DuPont Analysis Summary:\n"
    summary += "=" * 40 + "\n\n"
    
    summary += "Three-Stage DuPont:\n"
    summary += "-" * 30 + "\n"
    summary += f"Net Profit Margin: {components.get('net_profit_margin_pct', 0)}%\n"
    summary += f"Asset Turnover: {components.get('asset_turnover_x', 0)}x\n"
    summary += f"Equity Multiplier: {components.get('equity_multiplier_x', 0)}x\n"
    summary += f"\nROE: {components.get('roe_pct', 0)}%\n\n"
    
    if 'roe_decomposition' in components:
        summary += "Five-Stage Decomposition:\n"
        summary += "-" * 30 + "\n"
        for component, value in components['roe_decomposition'].items():
            if isinstance(value, float):
                if 'Margin' in component:
                    summary += f"{component}: {value*100:.2f}%\n"
                elif 'Turnover' in component:
                    summary += f"{component}: {value:.2f}x\n"
                else:
                    summary += f"{component}: {value:.2f}\n"
    
    # Interpretation
    summary += "\nInterpretation:\n"
    summary += "-" * 30 + "\n"
    
    margin = components.get('net_profit_margin_pct', 0)
    if margin > 15:
        summary += "• Strong profitability margins\n"
    elif margin > 8:
        summary += "• Moderate profitability margins\n"
    else:
        summary += "• Low profitability margins - focus on cost control\n"
    
    turnover = components.get('asset_turnover_x', 0)
    if turnover > 1.5:
        summary += "• Efficient asset utilization\n"
    elif turnover > 0.8:
        summary += "• Moderate asset utilization\n"
    else:
        summary += "• Low asset turnover - consider asset optimization\n"
    
    multiplier = components.get('equity_multiplier_x', 0)
    if multiplier > 3:
        summary += "• High financial leverage - elevated risk\n"
    elif multiplier > 2:
        summary += "• Moderate financial leverage\n"
    else:
        summary += "• Conservative capital structure\n"
    
    return summary
