"""
DCF Valuation Module
Calculates Free Cash Flow, Terminal Value, and Intrinsic Value per share.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List


def calculate_free_cash_flow(data: Dict[str, pd.DataFrame], year: str = None) -> Dict[str, float]:
    """
    Calculate Free Cash Flow for a given year.
    
    FCF = Operating Cash Flow - Capex
    
    Args:
        data: Dictionary containing cash_flow statement
        year: Specific year column (if None, uses latest)
        
    Returns:
        Dictionary with FCF components
    """
    cashflow = data.get('cash_flow', pd.DataFrame())
    
    if cashflow.empty:
        return {
            'operating_cash_flow': 0,
            'capex': 0,
            'free_cash_flow': 0
        }
    
    numeric_cols = cashflow.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return {
            'operating_cash_flow': 0,
            'capex': 0,
            'free_cash_flow': 0
        }
    
    # Use specified year or latest
    col = year if year and year in cashflow.columns else numeric_cols[-1]
    
    def get_value(keyword):
        row = cashflow[cashflow.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            try:
                return float(row[col].values[0])
            except:
                return 0
        return 0
    
    # Get operating cash flow
    ocf = get_value('operating cash')
    
    # Get capex (usually negative in cash flow statement)
    capex = get_value('capex')
    if capex > 0:
        capex = -capex  # Make it negative for FCF calculation
    
    # Alternative: if capex not found, estimate from investing activities
    if capex == 0:
        investing_cf = get_value('investing')
        capex = investing_cf * 0.8 if investing_cf < 0 else 0  # Estimate 80% of investing CF
    
    # Calculate FCF
    fcf = ocf + capex  # capex is negative
    
    return {
        'operating_cash_flow': round(ocf, 2),
        'capex': round(capex, 2),
        'free_cash_flow': round(fcf, 2)
    }


def project_fcf(historical_fcf: float,
                growth_rates: List[float],
                margin_assumptions: Dict = None) -> pd.DataFrame:
    """
    Project future Free Cash Flows.
    
    Args:
        historical_fcf: Last year's FCF
        growth_rates: List of growth rates for each forecast year
        margin_assumptions: Optional margin improvement assumptions
        
    Returns:
        DataFrame with projected FCFs
    """
    projections = []
    current_fcf = historical_fcf
    
    for i, growth_rate in enumerate(growth_rates):
        # Apply growth rate
        current_fcf = current_fcf * (1 + growth_rate)
        
        projections.append({
            'Year': i + 1,
            'FCF': round(current_fcf, 2),
            'Growth Rate': round(growth_rate * 100, 2)
        })
    
    return pd.DataFrame(projections)


def calculate_terminal_value(final_fcf: float,
                              terminal_growth_rate: float,
                              wacc: float,
                              method: str = 'gordon') -> float:
    """
    Calculate Terminal Value.
    
    Args:
        final_fcf: Final projected year FCF
        terminal_growth_rate: Perpetual growth rate
        wacc: Weighted Average Cost of Capital
        method: 'gordon' for Gordon Growth Model, 'exit_multiple' for Exit Multiple
        
    Returns:
        Terminal Value
    """
    if method == 'gordon':
        # Gordon Growth Model: TV = FCF × (1 + g) / (WACC - g)
        if wacc <= terminal_growth_rate:
            # WACC must be greater than growth rate
            terminal_growth_rate = wacc - 0.01
        
        terminal_value = final_fcf * (1 + terminal_growth_rate) / (wacc - terminal_growth_rate)
    
    elif method == 'exit_multiple':
        # Exit Multiple Method (using EV/EBITDA multiple)
        exit_multiple = 10  # Default assumption
        terminal_value = final_fcf * exit_multiple
    
    else:
        terminal_value = 0
    
    return round(terminal_value, 2)


def discount_cash_flows(fcf_projections: pd.DataFrame,
                        terminal_value: float,
                        wacc: float) -> Dict[str, float]:
    """
    Discount future cash flows to present value.
    
    Args:
        fcf_projections: DataFrame with projected FCFs
        terminal_value: Terminal Value
        wacc: Discount rate
        
    Returns:
        Dictionary with PV calculations
    """
    if fcf_projections.empty:
        return {
            'pv_fcf': 0,
            'pv_terminal_value': 0,
            'enterprise_value': 0
        }
    
    # Calculate discount factors
    fcf_projections = fcf_projections.copy()
    fcf_projections['Discount Factor'] = 1 / ((1 + wacc) ** fcf_projections['Year'])
    fcf_projections['PV of FCF'] = fcf_projections['FCF'] * fcf_projections['Discount Factor']
    
    # Sum of PV of FCFs
    pv_fcf = fcf_projections['PV of FCF'].sum()
    
    # PV of Terminal Value
    n = len(fcf_projections)
    pv_terminal = terminal_value / ((1 + wacc) ** n)
    
    # Enterprise Value
    enterprise_value = pv_fcf + pv_terminal
    
    return {
        'pv_fcf': round(pv_fcf, 2),
        'pv_terminal_value': round(pv_terminal, 2),
        'enterprise_value': round(enterprise_value, 2),
        'fcf_details': fcf_projections.to_dict('records')
    }


def calculate_equity_value(enterprise_value: float,
                           net_debt: float,
                           preferred_stock: float = 0,
                           minority_interest: float = 0) -> float:
    """
    Calculate Equity Value from Enterprise Value.
    
    Equity Value = EV - Net Debt - Preferred Stock - Minority Interest
    
    Args:
        enterprise_value: Enterprise Value
        net_debt: Total Debt - Cash
        preferred_stock: Value of preferred stock
        minority_interest: Non-controlling interest
        
    Returns:
        Equity Value
    """
    equity_value = enterprise_value - net_debt - preferred_stock - minority_interest
    return max(round(equity_value, 2), 0)  # Ensure non-negative


def calculate_intrinsic_value_per_share(equity_value: float,
                                         shares_outstanding: float) -> float:
    """
    Calculate intrinsic value per share.
    
    Args:
        equity_value: Total Equity Value
        shares_outstanding: Number of shares outstanding
        
    Returns:
        Intrinsic value per share
    """
    if shares_outstanding <= 0:
        return 0
    
    return round(equity_value / shares_outstanding, 2)


def perform_dcf_valuation(data: Dict[str, pd.DataFrame],
                          wacc: float,
                          forecast_years: int = 5,
                          terminal_growth_rate: float = 0.03,
                          revenue_growth_rates: List[float] = None,
                          net_debt: float = None,
                          shares_outstanding: float = None,
                          current_price: float = None) -> Dict[str, any]:
    """
    Perform complete DCF valuation.
    
    Args:
        data: Dictionary containing financial statements
        wacc: Weighted Average Cost of Capital
        forecast_years: Number of years to forecast
        terminal_growth_rate: Perpetual growth rate
        revenue_growth_rates: Optional list of revenue growth rates
        net_debt: Net debt (Debt - Cash)
        shares_outstanding: Number of shares
        current_price: Current market price for comparison
        
    Returns:
        Dictionary with complete DCF analysis
    """
    # Get historical FCF
    historical_fcf_data = calculate_free_cash_flow(data)
    historical_fcf = historical_fcf_data['free_cash_flow']
    
    if historical_fcf <= 0:
        # If negative FCF, use a simplified approach based on earnings
        income = data.get('income_statement', pd.DataFrame())
        if not income.empty:
            numeric_cols = income.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                net_profit_row = income[income.iloc[:, 0].str.lower().str.contains('net profit')]
                if not net_profit_row.empty:
                    historical_fcf = float(net_profit_row[numeric_cols[-1]].values[0]) * 0.8
    
    # Generate growth rates if not provided
    if revenue_growth_rates is None:
        # Start with higher growth, tapering down to terminal rate
        base_growth = 0.12  # 12% initial growth
        revenue_growth_rates = [base_growth - (i * 0.02) for i in range(forecast_years)]
        revenue_growth_rates = [max(r, terminal_growth_rate) for r in revenue_growth_rates]
    
    # Project FCF
    fcf_projections = project_fcf(historical_fcf, revenue_growth_rates)
    
    # Calculate Terminal Value
    final_fcf = fcf_projections.iloc[-1]['FCF']
    terminal_value = calculate_terminal_value(final_fcf, terminal_growth_rate, wacc)
    
    # Discount Cash Flows
    dcfs = discount_cash_flows(fcf_projections, terminal_value, wacc)
    
    # Get Net Debt if not provided
    if net_debt is None:
        balance = data.get('balance_sheet', pd.DataFrame())
        if not balance.empty:
            numeric_cols = balance.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                latest_col = numeric_cols[-1]
                
                def get_value(keyword):
                    row = balance[balance.iloc[:, 0].str.lower().str.contains(keyword.lower())]
                    if not row.empty:
                        try:
                            return float(row[latest_col].values[0])
                        except:
                            return 0
                    return 0
                
                total_debt = get_value('long-term debt') + get_value('short-term debt')
                cash = get_value('cash') or get_value('cash and') or 0
                net_debt = total_debt - cash
        else:
            net_debt = 0
    
    # Calculate Equity Value
    equity_value = calculate_equity_value(dcfs['enterprise_value'], net_debt)
    
    # Calculate Intrinsic Value per Share
    if shares_outstanding is None:
        # Estimate from book value
        shares_outstanding = 10  # Default assumption
    
    intrinsic_value = calculate_intrinsic_value_per_share(equity_value, shares_outstanding)
    
    # Compare with current price
    valuation_summary = {}
    if current_price and current_price > 0:
        upside_downside = ((intrinsic_value - current_price) / current_price) * 100
        valuation_summary = {
            'current_price': current_price,
            'intrinsic_value': intrinsic_value,
            'upside_downside_pct': round(upside_downside, 2),
            'recommendation': 'BUY' if upside_downside > 15 else ('SELL' if upside_downside < -15 else 'HOLD')
        }
    
    return {
        'historical_fcf': historical_fcf_data,
        'fcf_projections': fcf_projections,
        'terminal_value': terminal_value,
        'dcf_results': dcfs,
        'net_debt': net_debt,
        'equity_value': equity_value,
        'intrinsic_value_per_share': intrinsic_value,
        'shares_outstanding': shares_outstanding,
        'valuation_summary': valuation_summary,
        'assumptions': {
            'wacc': wacc,
            'terminal_growth_rate': terminal_growth_rate,
            'forecast_years': forecast_years,
            'revenue_growth_rates': revenue_growth_rates
        }
    }


def sensitivity_analysis(data: Dict[str, pd.DataFrame],
                         base_wacc: float,
                         base_terminal_growth: float,
                         wacc_range: List[float] = None,
                         growth_range: List[float] = None) -> pd.DataFrame:
    """
    Create DCF sensitivity analysis table.
    
    Args:
        data: Financial data dictionary
        base_wacc: Base WACC
        base_terminal_growth: Base terminal growth rate
        wacc_range: Range of WACC values to test
        growth_range: Range of growth rates to test
        
    Returns:
        DataFrame with sensitivity matrix
    """
    if wacc_range is None:
        wacc_range = [base_wacc - 0.02, base_wacc - 0.01, base_wacc, 
                      base_wacc + 0.01, base_wacc + 0.02]
    
    if growth_range is None:
        growth_range = [base_terminal_growth - 0.01, base_terminal_growth,
                        base_terminal_growth + 0.01, base_terminal_growth + 0.02]
    
    results = []
    
    for wacc in wacc_range:
        row = {'WACC': round(wacc * 100, 1)}
        for growth in growth_range:
            dcf_result = perform_dcf_valuation(
                data=data,
                wacc=wacc,
                terminal_growth_rate=growth
            )
            col_name = f"{growth*100:.1f}%"
            row[col_name] = dcf_result['intrinsic_value_per_share']
        results.append(row)
    
    return pd.DataFrame(results)
