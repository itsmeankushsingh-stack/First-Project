"""
Cost of Capital Module
Calculates Cost of Equity (CAPM), Cost of Debt, and WACC.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def get_risk_free_rate(country: str = 'IN') -> float:
    """
    Get risk-free rate based on country.
    
    Args:
        country: Country code ('IN' for India, 'US' for USA)
        
    Returns:
        Risk-free rate as decimal
    """
    # Current approximate 10-year government bond yields
    risk_free_rates = {
        'IN': 0.070,   # ~7% for India 10Y G-Sec
        'US': 0.042,   # ~4.2% for US 10Y Treasury
        'UK': 0.040,
        'DE': 0.025,
        'JP': 0.008
    }
    
    return risk_free_rates.get(country, 0.07)


def get_market_risk_premium(country: str = 'IN') -> float:
    """
    Get equity risk premium for the market.
    
    Args:
        country: Country code
        
    Returns:
        Market risk premium as decimal
    """
    # Typical equity risk premiums by market
    mrp = {
        'IN': 0.065,   # ~6.5% for India
        'US': 0.050,   # ~5% for US
        'UK': 0.048,
        'DE': 0.050,
        'JP': 0.045
    }
    
    return mrp.get(country, 0.06)


def calculate_cost_of_equity_capm(beta: float, 
                                   risk_free_rate: Optional[float] = None,
                                   market_risk_premium: Optional[float] = None,
                                   country: str = 'IN') -> Dict[str, float]:
    """
    Calculate cost of equity using CAPM.
    
    Formula: Re = Rf + β × (Rm - Rf)
    
    Args:
        beta: Stock beta
        risk_free_rate: Risk-free rate (optional, will use default if not provided)
        market_risk_premium: Market risk premium (optional)
        country: Country code for defaults
        
    Returns:
        Dictionary with cost of equity and components
    """
    if risk_free_rate is None:
        risk_free_rate = get_risk_free_rate(country)
    
    if market_risk_premium is None:
        market_risk_premium = get_market_risk_premium(country)
    
    # CAPM formula
    cost_of_equity = risk_free_rate + beta * market_risk_premium
    
    return {
        'cost_of_equity': round(cost_of_equity, 4),
        'cost_of_equity_pct': round(cost_of_equity * 100, 2),
        'risk_free_rate': round(risk_free_rate, 4),
        'beta': round(beta, 4),
        'market_risk_premium': round(market_risk_premium, 4),
        'beta_premium': round(beta * market_risk_premium, 4)
    }


def calculate_cost_of_debt(data: Dict[str, pd.DataFrame], 
                           tax_rate: float = 0.25) -> Dict[str, float]:
    """
    Calculate cost of debt from financial statements.
    
    Args:
        data: Dictionary containing income_statement and balance_sheet
        tax_rate: Corporate tax rate
        
    Returns:
        Dictionary with pre-tax and after-tax cost of debt
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if income.empty or balance.empty:
        # Return default values
        return {
            'pre_tax_cost_of_debt': 0.10,
            'after_tax_cost_of_debt': 0.10 * (1 - tax_rate),
            'tax_rate': tax_rate,
            'interest_expense': 0,
            'total_debt': 0
        }
    
    # Get latest numeric column
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        return {
            'pre_tax_cost_of_debt': 0.10,
            'after_tax_cost_of_debt': 0.10 * (1 - tax_rate),
            'tax_rate': tax_rate
        }
    
    latest_col_i = numeric_cols_i[-1]
    latest_col_b = numeric_cols_b[-1]
    
    # Extract interest expense
    interest_row = income[income.iloc[:, 0].str.lower().str.contains('interest')]
    interest_expense = 0
    if not interest_row.empty:
        try:
            interest_expense = abs(float(interest_row[latest_col_i].values[0]))
        except:
            pass
    
    # Extract total debt
    total_debt = 0
    
    lt_debt_row = balance[balance.iloc[:, 0].str.lower().str.contains('long-term debt')]
    if not lt_debt_row.empty:
        try:
            total_debt += float(lt_debt_row[latest_col_b].values[0])
        except:
            pass
    
    st_debt_row = balance[balance.iloc[:, 0].str.lower().str.contains('short-term debt')]
    if not st_debt_row.empty:
        try:
            total_debt += float(st_debt_row[latest_col_b].values[0])
        except:
            pass
    
    # Calculate pre-tax cost of debt
    if total_debt > 0:
        pre_tax_cost = interest_expense / total_debt
    else:
        pre_tax_cost = 0.10  # Default estimate
    
    # After-tax cost of debt
    after_tax_cost = pre_tax_cost * (1 - tax_rate)
    
    return {
        'pre_tax_cost_of_debt': round(pre_tax_cost, 4),
        'pre_tax_cost_of_debt_pct': round(pre_tax_cost * 100, 2),
        'after_tax_cost_of_debt': round(after_tax_cost, 4),
        'after_tax_cost_of_debt_pct': round(after_tax_cost * 100, 2),
        'tax_rate': tax_rate,
        'interest_expense': interest_expense,
        'total_debt': total_debt
    }


def calculate_wacc(cost_of_equity: float,
                   cost_of_debt_after_tax: float,
                   equity_value: float,
                   debt_value: float,
                   preferred_value: float = 0) -> Dict[str, float]:
    """
    Calculate Weighted Average Cost of Capital (WACC).
    
    Formula: WACC = (E/V × Re) + (D/V × Rd × (1-t))
    
    Args:
        cost_of_equity: Cost of equity (Re)
        cost_of_debt_after_tax: After-tax cost of debt (Rd × (1-t))
        equity_value: Market value of equity
        debt_value: Market value of debt
        preferred_value: Market value of preferred stock
        
    Returns:
        Dictionary with WACC and components
    """
    # Total capital
    total_capital = equity_value + debt_value + preferred_value
    
    if total_capital == 0:
        return {
            'wacc': cost_of_equity,  # If no capital structure, use cost of equity
            'wacc_pct': round(cost_of_equity * 100, 2),
            'equity_weight': 1.0,
            'debt_weight': 0.0,
            'preferred_weight': 0.0
        }
    
    # Calculate weights
    equity_weight = equity_value / total_capital
    debt_weight = debt_value / total_capital
    preferred_weight = preferred_value / total_capital if preferred_value > 0 else 0
    
    # Calculate WACC
    wacc = (equity_weight * cost_of_equity) + (debt_weight * cost_of_debt_after_tax)
    
    return {
        'wacc': round(wacc, 4),
        'wacc_pct': round(wacc * 100, 2),
        'equity_weight': round(equity_weight, 4),
        'debt_weight': round(debt_weight, 4),
        'preferred_weight': round(preferred_weight, 4),
        'total_capital': round(total_capital, 2),
        'equity_component': round(equity_weight * cost_of_equity, 4),
        'debt_component': round(debt_weight * cost_of_debt_after_tax, 4)
    }


def get_market_values(data: Dict[str, pd.DataFrame], 
                      current_price: float = None,
                      shares_outstanding: float = None) -> Dict[str, float]:
    """
    Get market values of equity and debt.
    
    Args:
        data: Dictionary containing balance_sheet
        current_price: Current stock price
        shares_outstanding: Number of shares outstanding
        
    Returns:
        Dictionary with market values
    """
    balance = data.get('balance_sheet', pd.DataFrame())
    
    result = {
        'market_cap': 0,
        'enterprise_value': 0,
        'debt_value': 0,
        'cash_value': 0
    }
    
    if balance.empty:
        return result
    
    numeric_cols = balance.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return result
    
    latest_col = numeric_cols[-1]
    
    def get_value(keyword):
        row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[latest_col].values[0])
            except:
                return 0
        return 0
    
    # Get book values from balance sheet
    equity_book = get_value('total equity') or get_value('equity') or 0
    total_debt = get_value('long-term debt') + get_value('short-term debt')
    cash = get_value('cash') or get_value('cash and') or 0
    
    # Use market cap if provided, otherwise use book value
    if current_price and shares_outstanding:
        result['market_cap'] = current_price * shares_outstanding
    elif equity_book > 0:
        result['market_cap'] = equity_book  # Use book value as proxy
    
    result['debt_value'] = total_debt
    result['cash_value'] = cash
    
    # Enterprise Value = Market Cap + Debt - Cash
    result['enterprise_value'] = result['market_cap'] + total_debt - cash
    
    return result


def comprehensive_wacc_analysis(data: Dict[str, pd.DataFrame],
                                 beta: float = 1.0,
                                 current_price: float = None,
                                 tax_rate: float = 0.25,
                                 country: str = 'IN') -> Dict[str, any]:
    """
    Perform comprehensive WACC analysis.
    
    Args:
        data: Dictionary containing financial statements
        beta: Stock beta
        current_price: Current stock price
        tax_rate: Corporate tax rate
        country: Country code
        
    Returns:
        Dictionary with complete WACC analysis
    """
    # Cost of Equity (CAPM)
    coe = calculate_cost_of_equity_capm(beta, country=country)
    
    # Cost of Debt
    cod = calculate_cost_of_debt(data, tax_rate)
    
    # Market Values
    mv = get_market_values(data, current_price)
    
    # If no market cap available, estimate from book value
    if mv['market_cap'] == 0:
        balance = data.get('balance_sheet', pd.DataFrame())
        if not balance.empty:
            numeric_cols = balance.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                latest_col = numeric_cols[-1]
                equity_row = balance[balance.iloc[:, 0].str.lower().str.contains('equity')]
                if not equity_row.empty:
                    try:
                        mv['market_cap'] = float(equity_row[latest_col].values[0])
                    except:
                        mv['market_cap'] = 1000  # Default assumption
    
    # WACC Calculation
    wacc_result = calculate_wacc(
        cost_of_equity=coe['cost_of_equity'],
        cost_of_debt_after_tax=cod['after_tax_cost_of_debt'],
        equity_value=mv['market_cap'],
        debt_value=mv['debt_value']
    )
    
    return {
        'cost_of_equity': coe,
        'cost_of_debt': cod,
        'market_values': mv,
        'wacc': wacc_result,
        'summary': generate_wacc_summary(coe, cod, wacc_result)
    }


def generate_wacc_summary(coe: Dict, cod: Dict, wacc: Dict) -> str:
    """
    Generate text summary of WACC analysis.
    
    Args:
        coe: Cost of equity dictionary
        cod: Cost of debt dictionary
        wacc: WACC dictionary
        
    Returns:
        Text summary
    """
    summary = f"""
    WACC Analysis Summary:
    ---------------------
    Cost of Equity (CAPM): {coe['cost_of_equity_pct']}%
      - Risk-Free Rate: {coe['risk_free_rate']*100}%
      - Beta: {coe['beta']}
      - Market Risk Premium: {coe['market_risk_premium']*100}%
    
    Cost of Debt (After-Tax): {cod['after_tax_cost_of_debt_pct']}%
      - Pre-Tax Cost: {cod['pre_tax_cost_of_debt_pct']}%
      - Tax Rate: {cod['tax_rate']*100}%
    
    Capital Structure:
      - Equity Weight: {wacc['equity_weight']*100:.1f}%
      - Debt Weight: {wacc['debt_weight']*100:.1f}%
    
    WACC: {wacc['wacc_pct']}%
    """
    
    return summary.strip()
