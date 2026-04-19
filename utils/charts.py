"""
Chart Utilities Module
Provides Plotly chart generation functions.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def create_revenue_trend_chart(income_df: pd.DataFrame) -> go.Figure:
    """Create revenue trend line chart."""
    if income_df.empty:
        return go.Figure().add_annotation(text="No data available")
    
    numeric_cols = income_df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) == 0:
        return go.Figure().add_annotation(text="No numeric data")
    
    revenue_row = income_df[income_df.iloc[:, 0].str.lower().str.contains('revenue')]
    
    if revenue_row.empty:
        return go.Figure().add_annotation(text="Revenue data not found")
    
    values = revenue_row[numeric_cols].iloc[0].values
    years = list(numeric_cols)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, 
        y=values,
        mode='lines+markers',
        name='Revenue',
        line=dict(color='blue', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title='Revenue Trend',
        xaxis_title='Year',
        yaxis_title='Value',
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig


def create_profit_margin_chart(income_df: pd.DataFrame) -> go.Figure:
    """Create profit margin trend chart."""
    if income_df.empty:
        return go.Figure().add_annotation(text="No data available")
    
    numeric_cols = income_df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return go.Figure().add_annotation(text="Insufficient data")
    
    revenue_row = income_df[income_df.iloc[:, 0].str.lower().str.contains('revenue')]
    ebitda_row = income_df[income_df.iloc[:, 0].str.lower().str.contains('ebitda')]
    net_profit_row = income_df[income_df.iloc[:, 0].str.lower().str.contains('net profit')]
    
    if revenue_row.empty:
        return go.Figure().add_annotation(text="Revenue data not found")
    
    revenue_values = revenue_row[numeric_cols].iloc[0].values
    
    fig = go.Figure()
    
    if not ebitda_row.empty:
        ebitda_values = ebitda_row[numeric_cols].iloc[0].values
        ebitda_margins = [e/r*100 if r > 0 else 0 for e, r in zip(ebitda_values, revenue_values)]
        fig.add_trace(go.Scatter(x=list(numeric_cols), y=ebitda_margins, 
                                 mode='lines+markers', name='EBITDA Margin'))
    
    if not net_profit_row.empty:
        net_values = net_profit_row[numeric_cols].iloc[0].values
        net_margins = [n/r*100 if r > 0 else 0 for n, r in zip(net_values, revenue_values)]
        fig.add_trace(go.Scatter(x=list(numeric_cols), y=net_margins,
                                 mode='lines+markers', name='Net Margin'))
    
    fig.update_layout(
        title='Profit Margins Trend',
        xaxis_title='Year',
        yaxis_title='Margin (%)',
        template='plotly_white',
        yaxis=dict(tickformat='.1f')
    )
    
    return fig


def create_ratio_bar_chart(ratios: Dict[str, Dict[str, float]]) -> go.Figure:
    """Create bar chart for key ratios."""
    categories = []
    values = []
    
    for category, ratio_dict in ratios.items():
        for ratio_name, value in ratio_dict.items():
            if value is not None:
                categories.append(f"{ratio_name}")
                values.append(value)
    
    if not values:
        return go.Figure().add_annotation(text="No ratio data available")
    
    fig = go.Figure(data=[
        go.Bar(name='Value', x=categories, y=values, 
               marker_color=['green' if v > 0 else 'red' for v in values])
    ])
    
    fig.update_layout(
        title='Key Financial Ratios',
        xaxis_title='Ratio',
        yaxis_title='Value',
        template='plotly_white',
        showlegend=False,
        xaxis={'tickangle': -45}
    )
    
    return fig


def create_dcf_waterfall_chart(dcf_result: Dict) -> go.Figure:
    """Create waterfall chart for DCF valuation."""
    if not dcf_result or 'dcf_results' not in dcf_result:
        return go.Figure().add_annotation(text="No DCF data available")
    
    dcf = dcf_result['dcf_results']
    
    measures = ['relative', 'relative', 'total']
    labels = ['PV of FCF', 'PV of Terminal Value', 'Enterprise Value']
    values = [
        dcf.get('pv_fcf', 0),
        dcf.get('pv_terminal_value', 0),
        dcf.get('enterprise_value', 0)
    ]
    
    fig = go.Figure(go.Waterfall(
        name="DCF Valuation",
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        textposition="outside",
        connector={"line": {"color": "rgb(63, 63, 63)"}},
    ))
    
    fig.update_layout(
        title='DCF Valuation Breakdown',
        showlegend=False,
        template='plotly_white'
    )
    
    return fig


def create_forecast_chart(forecast_df: pd.DataFrame, historical_values: List[float] = None) -> go.Figure:
    """Create forecast chart with historical data."""
    fig = go.Figure()
    
    if historical_values:
        hist_years = list(range(len(historical_values)))
        fig.add_trace(go.Scatter(
            x=hist_years, y=historical_values,
            mode='lines+markers',
            name='Historical',
            line=dict(color='blue', dash='solid')
        ))
    
    if not forecast_df.empty:
        fig.add_trace(go.Scatter(
            x=forecast_df['Year'], y=forecast_df['Revenue'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='green', dash='dash')
        ))
    
    fig.update_layout(
        title='Revenue Forecast',
        xaxis_title='Year',
        yaxis_title='Revenue',
        template='plotly_white'
    )
    
    return fig


def create_football_field_chart(valuations: Dict[str, float]) -> go.Figure:
    """Create football field chart showing valuation ranges."""
    methods = list(valuations.keys())
    values = list(valuations.values())
    
    if not values:
        return go.Figure().add_annotation(text="No valuation data")
    
    # Create horizontal bars
    fig = go.Figure()
    
    colors = ['red' if v < min(values)*1.1 else 'green' for v in values]
    
    fig.add_trace(go.Bar(
        y=methods,
        x=values,
        orientation='h',
        marker_color=colors,
        text=[f'{v:.2f}' for v in values],
        textposition='outside'
    ))
    
    fig.update_layout(
        title='Football Field - Valuation Range',
        xaxis_title='Value per Share',
        yaxis_title='Valuation Method',
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def create_dupont_chart(dupont_components: Dict[str, float]) -> go.Figure:
    """Create DuPont analysis visualization."""
    if not dupont_components:
        return go.Figure().add_annotation(text="No DuPont data")
    
    labels = ['Net Profit Margin', 'Asset Turnover', 'Equity Multiplier', 'ROE']
    values = [
        dupont_components.get('net_profit_margin_pct', 0),
        dupont_components.get('asset_turnover_x', 0),
        dupont_components.get('equity_multiplier_x', 0),
        dupont_components.get('roe_pct', 0)
    ]
    
    fig = go.Figure(data=[
        go.Bar(x=labels, y=values, 
               marker_color=['blue', 'orange', 'green', 'red'])
    ])
    
    fig.update_layout(
        title='DuPont Analysis',
        yaxis_title='Value',
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def create_scenario_chart(scenarios: Dict[str, pd.DataFrame]) -> go.Figure:
    """Create scenario comparison chart (Bull/Base/Bear)."""
    fig = go.Figure()
    
    colors = {'bull': 'green', 'base': 'blue', 'bear': 'red'}
    
    for scenario_name, df in scenarios.items():
        if not df.empty:
            fig.add_trace(go.Scatter(
                x=df['Year'], y=df['Revenue'],
                mode='lines+markers',
                name=scenario_name.capitalize(),
                line=dict(color=colors.get(scenario_name, 'gray'))
            ))
    
    fig.update_layout(
        title='Scenario Analysis - Revenue Projection',
        xaxis_title='Year',
        yaxis_title='Revenue',
        template='plotly_white'
    )
    
    return fig


def create_common_size_chart(common_size_df: pd.DataFrame, top_n: int = 5) -> go.Figure:
    """Create common size statement chart."""
    if common_size_df.empty:
        return go.Figure().add_annotation(text="No data")
    
    # Get latest year column
    numeric_cols = common_size_df.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) == 0:
        return go.Figure().add_annotation(text="No numeric data")
    
    latest_col = numeric_cols[-1]
    
    # Get top N items by absolute value
    df_sorted = common_size_df.copy()
    df_sorted['abs_value'] = df_sorted[latest_col].abs()
    df_top = df_sorted.nlargest(top_n + 1, 'abs_value').iloc[1:]  # Exclude header row
    
    fig = go.Figure(data=[
        go.Bar(
            x=df_top.iloc[:, 0],  # Metric names
            y=df_top[latest_col],
            marker_color='steelblue'
        )
    ])
    
    fig.update_layout(
        title=f'Common Size Statement - {latest_col}',
        xaxis_title='Item',
        yaxis_title='% of Revenue',
        template='plotly_white',
        xaxis={'tickangle': -45}
    )
    
    return fig
