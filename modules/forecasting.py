"""
Forecasting Module
Provides revenue, margin, capex, and working capital forecasting.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from scipy import stats


def calculate_historical_growth_rates(df: pd.DataFrame, metric_name: str) -> Tuple[float, float, list]:
    """
    Calculate historical growth rates for a specific metric.
    
    Args:
        df: Financial DataFrame
        metric_name: Name of the metric to analyze
        
    Returns:
        Tuple of (CAGR, average YoY growth, list of yearly growth rates)
    """
    if df.empty:
        return 0.0, 0.0, []
    
    # Find the metric row
    metric_row = df[df.iloc[:, 0].str.lower().str.contains(metric_name.lower())]
    
    if metric_row.empty:
        return 0.0, 0.0, []
    
    # Get numeric columns only
    numeric_cols = metric_row.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return 0.0, 0.0, []
    
    values = metric_row[numeric_cols].iloc[0].values.astype(float)
    years = len(values)
    
    # Calculate CAGR
    if values[0] > 0 and values[-1] > 0:
        cagr = ((values[-1] / values[0]) ** (1 / (years - 1))) - 1
    else:
        cagr = 0.0
    
    # Calculate YoY growth rates
    yoy_growth = []
    for i in range(1, len(values)):
        if values[i-1] > 0:
            yoy_growth.append((values[i] - values[i-1]) / values[i-1])
        else:
            yoy_growth.append(0.0)
    
    avg_yoy = np.mean(yoy_growth) if yoy_growth else 0.0
    
    return cagr, avg_yoy, yoy_growth


def forecast_revenue(data: Dict[str, pd.DataFrame], 
                     forecast_years: int = 5,
                     user_growth_rate: Optional[float] = None) -> pd.DataFrame:
    """
    Forecast revenue for future years.
    
    Args:
        data: Dictionary containing income_statement
        forecast_years: Number of years to forecast
        user_growth_rate: Optional user-provided growth rate
        
    Returns:
        DataFrame with revenue forecasts
    """
    income = data.get('income_statement', pd.DataFrame())
    
    if income.empty:
        return pd.DataFrame()
    
    # Get historical revenue growth
    cagr, avg_yoy, _ = calculate_historical_growth_rates(income, 'revenue')
    
    # Use user-provided rate or default to CAGR with conservative adjustment
    if user_growth_rate is not None:
        growth_rate = user_growth_rate
    else:
        # Use lower of CAGR or average YoY, with conservative bias
        growth_rate = min(cagr, avg_yoy) * 0.9  # 10% conservative adjustment
    
    # Get latest revenue
    numeric_cols = income.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return pd.DataFrame()
    
    latest_col = numeric_cols[-1]
    revenue_row = income[income.iloc[:, 0].str.lower().str.contains('revenue')]
    
    if revenue_row.empty:
        return pd.DataFrame()
    
    latest_revenue = revenue_row[latest_col].values[0]
    latest_year = int(latest_col)
    
    # Create forecast
    forecast_data = {
        'Year': list(range(latest_year + 1, latest_year + forecast_years + 1)),
        'Revenue': [],
        'Growth Rate (%)': [growth_rate * 100] * forecast_years
    }
    
    current_revenue = latest_revenue
    for year in forecast_data['Year']:
        current_revenue = current_revenue * (1 + growth_rate)
        forecast_data['Revenue'].append(round(current_revenue, 2))
    
    return pd.DataFrame(forecast_data)


def forecast_margins(data: Dict[str, pd.DataFrame], 
                     forecast_years: int = 5,
                     target_ebitda_margin: Optional[float] = None) -> pd.DataFrame:
    """
    Forecast EBITDA and net margins.
    
    Args:
        data: Dictionary containing income_statement
        forecast_years: Number of years to forecast
        target_ebitda_margin: Optional target margin
        
    Returns:
        DataFrame with margin forecasts
    """
    income = data.get('income_statement', pd.DataFrame())
    
    if income.empty:
        return pd.DataFrame()
    
    numeric_cols = income.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    
    # Get historical margins
    def get_margin_history(metric):
        row = income[income.iloc[:, 0].str.lower().str.contains(metric.lower())]
        if row.empty:
            return []
        values = row[numeric_cols].iloc[0].values.astype(float)
        revenue_row = income[income.iloc[:, 0].str.lower().str.contains('revenue')]
        if revenue_row.empty:
            return []
        revenue_values = revenue_row[numeric_cols].iloc[0].values.astype(float)
        return [v / r if r > 0 else 0 for v, r in zip(values, revenue_values)]
    
    ebitda_margins = get_margin_history('ebitda')
    net_margins = get_margin_history('net profit')
    
    # Calculate average margins
    avg_ebitda_margin = np.mean(ebitda_margins) if ebitda_margins else 0.25
    avg_net_margin = np.mean(net_margins) if net_margins else 0.12
    
    # Use target if provided, otherwise use historical average
    if target_ebitda_margin is not None:
        ebitda_margin = target_ebitda_margin / 100
    else:
        ebitda_margin = avg_ebitda_margin
    
    # Assume slight margin improvement over time (0.5% per year)
    margin_improvement = 0.005
    
    latest_year = int(numeric_cols[-1])
    
    forecast_data = {
        'Year': list(range(latest_year + 1, latest_year + forecast_years + 1)),
        'EBITDA Margin (%)': [],
        'Net Margin (%)': []
    }
    
    for i, year in enumerate(forecast_data['Year']):
        projected_ebitda_margin = min(ebitda_margin + (i * margin_improvement), 0.40)  # Cap at 40%
        projected_net_margin = min(avg_net_margin + (i * margin_improvement * 0.5), 0.25)  # Cap at 25%
        
        forecast_data['EBITDA Margin (%)'].append(round(projected_ebitda_margin * 100, 2))
        forecast_data['Net Margin (%)'].append(round(projected_net_margin * 100, 2))
    
    return pd.DataFrame(forecast_data)


def forecast_capex(data: Dict[str, pd.DataFrame], 
                   revenue_forecast: pd.DataFrame,
                   forecast_years: int = 5) -> pd.DataFrame:
    """
    Forecast capital expenditures based on historical capex/revenue ratio.
    
    Args:
        data: Dictionary containing cash_flow and income_statement
        revenue_forecast: Revenue forecast DataFrame
        forecast_years: Number of years to forecast
        
    Returns:
        DataFrame with capex forecasts
    """
    cashflow = data.get('cash_flow', pd.DataFrame())
    income = data.get('income_statement', pd.DataFrame())
    
    # Default capex forecast if no data available
    if revenue_forecast.empty:
        return pd.DataFrame()
    
    # Calculate historical capex as % of revenue
    capex_ratio = 0.05  # Default 5%
    
    if not cashflow.empty and not income.empty:
        capex_row = cashflow[cashflow.iloc[:, 0].str.lower().str.contains('capex')]
        revenue_row = income[income.iloc[:, 0].str.lower().str.contains('revenue')]
        
        if not capex_row.empty and not revenue_row.empty:
            numeric_cols_cf = cashflow.select_dtypes(include=[np.number]).columns
            numeric_cols_inc = income.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols_cf) > 0 and len(numeric_cols_inc) > 0:
                capex_values = capex_row[numeric_cols_cf].iloc[0].abs().values
                revenue_values = revenue_row[numeric_cols_inc].iloc[0].values
                
                ratios = [c / r if r > 0 else 0 for c, r in zip(capex_values, revenue_values)]
                capex_ratio = np.mean(ratios) if ratios else 0.05
    
    forecast_data = {
        'Year': revenue_forecast['Year'].tolist(),
        'Capex': [],
        'Capex % of Revenue': [capex_ratio * 100] * len(revenue_forecast)
    }
    
    for revenue in revenue_forecast['Revenue']:
        forecast_data['Capex'].append(round(revenue * capex_ratio, 2))
    
    return pd.DataFrame(forecast_data)


def forecast_working_capital(data: Dict[str, pd.DataFrame],
                              revenue_forecast: pd.DataFrame,
                              forecast_years: int = 5) -> pd.DataFrame:
    """
    Forecast working capital requirements.
    
    Args:
        data: Dictionary containing balance_sheet
        revenue_forecast: Revenue forecast DataFrame
        forecast_years: Number of years to forecast
        
    Returns:
        DataFrame with working capital forecasts
    """
    balance = data.get('balance_sheet', pd.DataFrame())
    
    if revenue_forecast.empty:
        return pd.DataFrame()
    
    # Calculate historical working capital as % of revenue
    wc_ratio = 0.15  # Default 15%
    
    if not balance.empty:
        current_assets_row = balance[balance.iloc[:, 0].str.lower().str.contains('current assets')]
        current_liab_row = balance[balance.iloc[:, 0].str.lower().str.contains('current liabilities')]
        
        if not current_assets_row.empty and not current_liab_row.empty:
            numeric_cols = balance.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                ca_values = current_assets_row[numeric_cols].iloc[0].values
                cl_values = current_liab_row[numeric_cols].iloc[0].values
                
                # Get revenue for ratio calculation
                income = data.get('income_statement', pd.DataFrame())
                if not income.empty:
                    revenue_row = income[income.iloc[:, 0].str.lower().str.contains('revenue')]
                    if not revenue_row.empty:
                        rev_numeric = income.select_dtypes(include=[np.number]).columns
                        if len(rev_numeric) > 0:
                            rev_values = revenue_row[rev_numeric].iloc[0].values
                            
                            wc_values = [ca - cl for ca, cl in zip(ca_values, cl_values)]
                            ratios = [wc / r if r > 0 else 0 for wc, r in zip(wc_values, rev_values)]
                            wc_ratio = np.mean(ratios) if ratios else 0.15
    
    forecast_data = {
        'Year': revenue_forecast['Year'].tolist(),
        'Working Capital': [],
        'Change in WC': [],
        'WC % of Revenue': [wc_ratio * 100] * len(revenue_forecast)
    }
    
    prev_wc = 0
    for i, revenue in enumerate(revenue_forecast['Revenue']):
        wc = revenue * wc_ratio
        change = wc - prev_wc if i > 0 else 0
        forecast_data['Working Capital'].append(round(wc, 2))
        forecast_data['Change in WC'].append(round(change, 2))
        prev_wc = wc
    
    return pd.DataFrame(forecast_data)


def create_full_forecast(data: Dict[str, pd.DataFrame],
                         forecast_years: int = 5,
                         user_assumptions: Optional[Dict] = None) -> Dict[str, pd.DataFrame]:
    """
    Create comprehensive financial forecast.
    
    Args:
        data: Dictionary containing all financial statements
        forecast_years: Number of years to forecast
        user_assumptions: Optional dictionary with user-provided assumptions
        
    Returns:
        Dictionary with all forecast components
    """
    user_assumptions = user_assumptions or {}
    
    # Revenue forecast
    revenue_forecast = forecast_revenue(
        data, 
        forecast_years,
        user_assumptions.get('revenue_growth_rate')
    )
    
    # Margin forecast
    margin_forecast = forecast_margins(
        data,
        forecast_years,
        user_assumptions.get('target_ebitda_margin')
    )
    
    # Capex forecast
    capex_forecast = forecast_capex(data, revenue_forecast, forecast_years)
    
    # Working capital forecast
    wc_forecast = forecast_working_capital(data, revenue_forecast, forecast_years)
    
    # Combine into pro forma income statement
    pro_forma = pd.DataFrame({
        'Year': revenue_forecast['Year']
    })
    
    pro_forma['Revenue'] = revenue_forecast['Revenue']
    
    if not margin_forecast.empty:
        pro_forma['EBITDA Margin (%)'] = margin_forecast['EBITDA Margin (%)']
        pro_forma['EBITDA'] = [r * m / 100 for r, m in zip(pro_forma['Revenue'], margin_forecast['EBITDA Margin (%)'])]
        pro_forma['Net Margin (%)'] = margin_forecast['Net Margin (%)']
        pro_forma['Net Profit'] = [r * m / 100 for r, m in zip(pro_forma['Revenue'], margin_forecast['Net Margin (%)'])]
    
    if not capex_forecast.empty:
        pro_forma['Capex'] = capex_forecast['Capex']
    
    if not wc_forecast.empty:
        pro_forma['Change in WC'] = wc_forecast['Change in WC']
    
    return {
        'revenue': revenue_forecast,
        'margins': margin_forecast,
        'capex': capex_forecast,
        'working_capital': wc_forecast,
        'pro_forma': pro_forma
    }


def scenario_forecast(data: Dict[str, pd.DataFrame],
                      base_growth: float = None,
                      bull_growth: float = None,
                      bear_growth: float = None,
                      forecast_years: int = 5) -> Dict[str, pd.DataFrame]:
    """
    Create bull, base, and bear scenario forecasts.
    
    Args:
        data: Dictionary containing financial statements
        base_growth: Base case growth rate
        bull_growth: Bull case growth rate
        bear_growth: Bear case growth rate
        forecast_years: Number of years to forecast
        
    Returns:
        Dictionary with scenario forecasts
    """
    # Get historical growth if not provided
    if base_growth is None:
        cagr, _, _ = calculate_historical_growth_rates(
            data.get('income_statement', pd.DataFrame()), 
            'revenue'
        )
        base_growth = cagr
    
    # Set bull and bear cases if not provided
    if bull_growth is None:
        bull_growth = base_growth * 1.5  # 50% higher than base
    if bear_growth is None:
        bear_growth = base_growth * 0.5  # 50% lower than base
    
    scenarios = {}
    
    for scenario_name, growth_rate in [('Bull', bull_growth), ('Base', base_growth), ('Bear', bear_growth)]:
        forecast = forecast_revenue(data, forecast_years, growth_rate)
        forecast['Scenario'] = scenario_name
        scenarios[scenario_name.lower()] = forecast
    
    return scenarios
