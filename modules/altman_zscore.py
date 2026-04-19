"""
Altman Z-Score Module
Calculates bankruptcy risk prediction score.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def calculate_altman_z_score(data: Dict[str, pd.DataFrame], 
                              market_value_equity: float = None) -> Dict[str, any]:
    """
    Calculate Altman Z-Score for bankruptcy prediction.
    
    For Public Manufacturing Companies:
    Z = 1.2X1 + 1.4X2 + 3.3X3 + 0.6X4 + 1.0X5
    
    Where:
    X1 = Working Capital / Total Assets
    X2 = Retained Earnings / Total Assets
    X3 = EBIT / Total Assets
    X4 = Market Value of Equity / Total Liabilities
    X5 = Sales / Total Assets
    
    Args:
        data: Dictionary containing financial statements
        market_value_equity: Market value of equity (if available)
        
    Returns:
        Dictionary with Z-score and interpretation
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    result = {
        'z_score': 0,
        'x1': 0,
        'x2': 0,
        'x3': 0,
        'x4': 0,
        'x5': 0,
        'interpretation': '',
        'risk_level': ''
    }
    
    if income.empty or balance.empty:
        result['interpretation'] = 'Insufficient data for Z-Score calculation'
        return result
    
    # Get latest values
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        result['interpretation'] = 'Insufficient data for Z-Score calculation'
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
    
    # Extract required metrics
    total_assets = get_balance_value('total assets')
    total_liabilities = get_balance_value('total liabilities')
    
    # Working Capital = Current Assets - Current Liabilities
    current_assets = get_balance_value('current assets')
    current_liabilities = get_balance_value('current liabilities')
    working_capital = current_assets - current_liabilities
    
    # Retained Earnings (approximate from Reserves)
    retained_earnings = get_balance_value('reserves')
    
    # EBIT (Operating Profit or EBITDA - Depreciation)
    ebit = get_income_value('operating') or get_income_value('ebitda') or get_income_value('profit before tax')
    
    # Sales/Revenue
    sales = get_income_value('revenue')
    
    # Market Value of Equity
    if market_value_equity is None:
        # Use book value as proxy
        market_value_equity = get_balance_value('total equity') or total_assets - total_liabilities
    
    # Calculate ratios
    if total_assets > 0:
        # X1: Working Capital / Total Assets
        result['x1'] = round(working_capital / total_assets, 4)
        
        # X2: Retained Earnings / Total Assets
        result['x2'] = round(retained_earnings / total_assets, 4)
        
        # X3: EBIT / Total Assets
        result['x3'] = round(ebit / total_assets, 4)
        
        # X5: Sales / Total Assets
        result['x5'] = round(sales / total_assets, 4)
    
    if total_liabilities > 0:
        # X4: Market Value of Equity / Total Liabilities
        result['x4'] = round(market_value_equity / total_liabilities, 4)
    
    # Calculate Z-Score (Public Manufacturing Model)
    result['z_score'] = round(
        1.2 * result['x1'] +
        1.4 * result['x2'] +
        3.3 * result['x3'] +
        0.6 * result['x4'] +
        1.0 * result['x5'],
        4
    )
    
    # Interpret Z-Score
    z = result['z_score']
    if z > 2.99:
        result['interpretation'] = 'Safe Zone - Low bankruptcy risk'
        result['risk_level'] = 'LOW'
    elif z > 1.81:
        result['interpretation'] = 'Grey Zone - Moderate bankruptcy risk'
        result['risk_level'] = 'MODERATE'
    else:
        result['interpretation'] = 'Distress Zone - High bankruptcy risk'
        result['risk_level'] = 'HIGH'
    
    return result


def calculate_altman_z_private(data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
    """
    Calculate Altman Z-Score for Private Companies.
    
    Z' = 0.717X1 + 0.847X2 + 3.107X3 + 0.420X4 + 0.998X5
    
    Where X4 uses Book Value of Equity instead of Market Value
    
    Args:
        data: Dictionary containing financial statements
        
    Returns:
        Dictionary with Z'-score and interpretation
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    result = {
        'z_prime_score': 0,
        'interpretation': '',
        'risk_level': ''
    }
    
    if income.empty or balance.empty:
        result['interpretation'] = 'Insufficient data'
        return result
    
    # First calculate standard components
    base_result = calculate_altman_z_score(data)
    
    # Use book value for X4
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    if len(numeric_cols_b) > 0:
        latest_col_b = numeric_cols_b[-1]
        
        def get_balance_value(keyword):
            row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
            if not row.empty:
                try:
                    return float(row[latest_col_b].values[0])
                except:
                    return 0
            return 0
        
        book_equity = get_balance_value('total equity')
        total_liabilities = get_balance_value('total liabilities')
        
        if total_liabilities > 0:
            x4_book = book_equity / total_liabilities
        else:
            x4_book = 0
    else:
        x4_book = 0
    
    # Calculate Z'-Score using book value
    result['z_prime_score'] = round(
        0.717 * base_result['x1'] +
        0.847 * base_result['x2'] +
        3.107 * base_result['x3'] +
        0.420 * x4_book +
        0.998 * base_result['x5'],
        4
    )
    
    # Interpretation for private companies
    z_prime = result['z_prime_score']
    if z_prime > 2.60:
        result['interpretation'] = 'Safe Zone - Low bankruptcy risk'
        result['risk_level'] = 'LOW'
    elif z_prime > 1.10:
        result['interpretation'] = 'Grey Zone - Moderate bankruptcy risk'
        result['risk_level'] = 'MODERATE'
    else:
        result['interpretation'] = 'Distress Zone - High bankruptcy risk'
        result['risk_level'] = 'HIGH'
    
    return result


def calculate_piotroski_f_score(data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
    """
    Calculate Piotroski F-Score for financial strength.
    
    Score ranges from 0-9 based on 9 criteria:
    1. Positive ROA
    2. Positive Operating Cash Flow
    3. Higher ROA than previous year
    4. OCF > Net Income (quality of earnings)
    5. Lower Long-term Debt ratio
    6. Higher Current Ratio
    7. No new shares issued
    8. Higher Gross Margin
    9. Higher Asset Turnover
    
    Args:
        data: Dictionary containing financial statements
        
    Returns:
        Dictionary with F-Score and component scores
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    cashflow = data.get('cash_flow', pd.DataFrame())
    
    result = {
        'f_score': 0,
        'components': {},
        'interpretation': ''
    }
    
    if income.empty or balance.empty:
        result['interpretation'] = 'Insufficient data'
        return result
    
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) < 2 or len(numeric_cols_b) < 2:
        result['interpretation'] = 'Need at least 2 years of data'
        return result
    
    latest_col = numeric_cols_i[-1]
    prev_col = numeric_cols_i[-2]
    
    def get_income_val(keyword, col):
        row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty and col in row.columns:
            try:
                return float(row[col].values[0])
            except:
                return 0
        return 0
    
    def get_balance_val(keyword, col):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty and col in row.columns:
            try:
                return float(row[col].values[0])
            except:
                return 0
        return 0
    
    score = 0
    
    # 1. Positive ROA
    net_income = get_income_val('net profit', latest_col)
    total_assets = get_balance_val('total assets', latest_col)
    roa = net_income / total_assets if total_assets > 0 else 0
    result['components']['Positive ROA'] = 1 if roa > 0 else 0
    score += result['components']['Positive ROA']
    
    # 2. Positive Operating Cash Flow
    if not cashflow.empty:
        numeric_cols_cf = cashflow.select_dtypes(include=[np.number]).columns
        if len(numeric_cols_cf) > 0:
            ocf_row = cashflow[cashflow.iloc[:, 0].str.lower().str.contains('operating cash')]
            if not ocf_row.empty:
                ocf = float(ocf_row[numeric_cols_cf[-1]].values[0])
                result['components']['Positive OCF'] = 1 if ocf > 0 else 0
                score += result['components']['Positive OCF']
    
    # 3. Higher ROA than previous year
    prev_net_income = get_income_val('net profit', prev_col)
    prev_assets = get_balance_val('total assets', prev_col)
    prev_roa = prev_net_income / prev_assets if prev_assets > 0 else 0
    result['components']['ROA Improvement'] = 1 if roa > prev_roa else 0
    score += result['components']['ROA Improvement']
    
    # 4. OCF > Net Income (Quality of Earnings)
    if 'Positive OCF' in result['components']:
        ocf_check = 1 if ocf > net_income else 0
        result['components']['Quality of Earnings'] = ocf_check
        score += ocf_check
    
    # 5. Lower Long-term Debt ratio
    lt_debt = get_balance_val('long-term debt', latest_col)
    prev_lt_debt = get_balance_val('long-term debt', prev_col)
    debt_ratio = lt_debt / total_assets if total_assets > 0 else 0
    prev_debt_ratio = prev_lt_debt / prev_assets if prev_assets > 0 else 0
    result['components']['Debt Reduction'] = 1 if debt_ratio < prev_debt_ratio else 0
    score += result['components']['Debt Reduction']
    
    # 6. Higher Current Ratio
    ca = get_balance_val('current assets', latest_col)
    cl = get_balance_val('current liabilities', latest_col)
    prev_ca = get_balance_val('current assets', prev_col)
    prev_cl = get_balance_val('current liabilities', prev_col)
    current_ratio = ca / cl if cl > 0 else 0
    prev_current_ratio = prev_ca / prev_cl if prev_cl > 0 else 0
    result['components']['Liquidity Improvement'] = 1 if current_ratio > prev_current_ratio else 0
    score += result['components']['Liquidity Improvement']
    
    # 7. No new shares issued (simplified - check if equity didn't increase significantly)
    equity = get_balance_val('total equity', latest_col)
    prev_equity = get_balance_val('total equity', prev_col)
    equity_change = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0
    result['components']['No Dilution'] = 1 if equity_change < 0.1 else 0  # Less than 10% increase
    score += result['components']['No Dilution']
    
    # 8. Higher Gross Margin
    revenue = get_income_val('revenue', latest_col)
    cogs = get_income_val('cost', latest_col)
    prev_revenue = get_income_val('revenue', prev_col)
    prev_cogs = get_income_val('cost', prev_col)
    gross_margin = (revenue - cogs) / revenue if revenue > 0 else 0
    prev_gross_margin = (prev_revenue - prev_cogs) / prev_revenue if prev_revenue > 0 else 0
    result['components']['Margin Improvement'] = 1 if gross_margin > prev_gross_margin else 0
    score += result['components']['Margin Improvement']
    
    # 9. Higher Asset Turnover
    asset_turnover = revenue / total_assets if total_assets > 0 else 0
    prev_asset_turnover = prev_revenue / prev_assets if prev_assets > 0 else 0
    result['components']['Efficiency Improvement'] = 1 if asset_turnover > prev_asset_turnover else 0
    score += result['components']['Efficiency Improvement']
    
    result['f_score'] = score
    
    # Interpretation
    if score >= 7:
        result['interpretation'] = 'Strong - Company shows strong financial health'
        result['strength'] = 'STRONG'
    elif score >= 4:
        result['interpretation'] = 'Moderate - Company shows average financial health'
        result['strength'] = 'MODERATE'
    else:
        result['interpretation'] = 'Weak - Company shows weak financial health'
        result['strength'] = 'WEAK'
    
    return result


def comprehensive_risk_analysis(data: Dict[str, pd.DataFrame],
                                 market_value_equity: float = None) -> Dict[str, any]:
    """
    Perform comprehensive bankruptcy/financial risk analysis.
    
    Args:
        data: Dictionary containing financial statements
        market_value_equity: Market value of equity
        
    Returns:
        Dictionary with all risk metrics
    """
    altman_public = calculate_altman_z_score(data, market_value_equity)
    altman_private = calculate_altman_z_private(data)
    piotroski = calculate_piotroski_f_score(data)
    
    return {
        'altman_z_public': altman_public,
        'altman_z_private': altman_private,
        'piotroski_f_score': piotroski,
        'overall_risk_assessment': generate_risk_summary(altman_public, piotroski)
    }


def generate_risk_summary(altman: Dict, piotroski: Dict) -> str:
    """
    Generate overall risk assessment summary.
    
    Args:
        altman: Altman Z-Score result
        piotroski: Piotroski F-Score result
        
    Returns:
        Text summary
    """
    summary = "Financial Risk Assessment Summary:\n"
    summary += "=" * 40 + "\n\n"
    
    summary += f"Altman Z-Score: {altman.get('z_score', 'N/A')}\n"
    summary += f"Risk Level: {altman.get('risk_level', 'N/A')}\n"
    summary += f"Assessment: {altman.get('interpretation', 'N/A')}\n\n"
    
    summary += f"Piotroski F-Score: {piotroski.get('f_score', 'N/A')}/9\n"
    summary += f"Financial Strength: {piotroski.get('strength', 'N/A')}\n"
    summary += f"Assessment: {piotroski.get('interpretation', 'N/A')}\n\n"
    
    # Combined assessment
    z_risk = altman.get('risk_level', 'MODERATE')
    f_strength = piotroski.get('strength', 'MODERATE')
    
    if z_risk == 'LOW' and f_strength in ['STRONG', 'MODERATE']:
        combined = "LOW RISK - Company appears financially stable"
    elif z_risk == 'HIGH' or f_strength == 'WEAK':
        combined = "HIGH RISK - Company shows signs of financial distress"
    else:
        combined = "MODERATE RISK - Monitor company fundamentals closely"
    
    summary += f"\nOverall Assessment: {combined}"
    
    return summary
