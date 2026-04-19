"""
Comparable Company Analysis Module
Calculates valuation multiples and peer comparison.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def calculate_pe_ratio(price: float, eps: float) -> Optional[float]:
    """Calculate P/E Ratio."""
    if eps <= 0:
        return None
    return round(price / eps, 2)


def calculate_pb_ratio(price: float, book_value_per_share: float) -> Optional[float]:
    """Calculate P/B Ratio."""
    if book_value_per_share <= 0:
        return None
    return round(price / book_value_per_share, 2)


def calculate_ev_ebitda(market_cap: float, 
                        debt: float, 
                        cash: float, 
                        ebitda: float) -> Optional[float]:
    """Calculate EV/EBITDA Ratio."""
    if ebitda <= 0:
        return None
    ev = market_cap + debt - cash
    return round(ev / ebitda, 2)


def calculate_ps_ratio(market_cap: float, revenue: float) -> Optional[float]:
    """Calculate P/S Ratio."""
    if revenue <= 0:
        return None
    return round(market_cap / revenue, 2)


def calculate_peg_ratio(pe_ratio: float, growth_rate: float) -> Optional[float]:
    """Calculate PEG Ratio (P/E to Growth)."""
    if growth_rate <= 0:
        return None
    return round(pe_ratio / (growth_rate * 100), 2)


def get_valuation_multiples(data: Dict[str, pd.DataFrame],
                            current_price: float = None,
                            shares_outstanding: float = None) -> Dict[str, float]:
    """
    Calculate all valuation multiples for a company.
    
    Args:
        data: Dictionary containing financial statements
        current_price: Current stock price
        shares_outstanding: Number of shares outstanding
        
    Returns:
        Dictionary with all valuation multiples
    """
    income = data.get('income_statement', pd.DataFrame())
    balance = data.get('balance_sheet', pd.DataFrame())
    
    multiples = {}
    
    if income.empty or balance.empty:
        return multiples
    
    # Get latest values
    numeric_cols_i = income.select_dtypes(include=[np.number]).columns
    numeric_cols_b = balance.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols_i) == 0 or len(numeric_cols_b) == 0:
        return multiples
    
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
    eps = get_income_value('eps')
    ebitda = get_income_value('ebitda')
    
    total_equity = get_balance_value('total equity')
    total_debt = get_balance_value('long-term debt') + get_balance_value('short-term debt')
    cash = get_balance_value('cash') or get_balance_value('cash and') or 0
    
    # Estimate shares outstanding if not provided
    if shares_outstanding is None:
        if eps and eps > 0 and net_profit:
            shares_outstanding = net_profit / eps
        else:
            shares_outstanding = 10  # Default assumption
    
    # Calculate market cap
    if current_price:
        market_cap = current_price * shares_outstanding
    else:
        market_cap = total_equity  # Use book value as proxy
    
    # Book value per share
    bvps = total_equity / shares_outstanding if shares_outstanding > 0 else 0
    
    # Calculate multiples
    if current_price:
        multiples['P/E'] = calculate_pe_ratio(current_price, eps) if eps else None
        multiples['P/B'] = calculate_pb_ratio(current_price, bvps) if bvps else None
    
    multiples['EV/EBITDA'] = calculate_ev_ebitda(market_cap, total_debt, cash, ebitda)
    multiples['P/S'] = calculate_ps_ratio(market_cap, revenue)
    
    # PEG Ratio (need growth rate)
    if 'P/E' in multiples and multiples['P/E']:
        # Estimate growth from historical data
        revenue_row = income[income.iloc[:, 0].str.lower().str.contains('revenue')]
        if not revenue_row.empty:
            rev_values = revenue_row[numeric_cols_i].iloc[0].values.astype(float)
            if len(rev_values) >= 2 and rev_values[0] > 0:
                cagr = ((rev_values[-1] / rev_values[0]) ** (1/(len(rev_values)-1))) - 1
                multiples['PEG'] = calculate_peg_ratio(multiples['P/E'], cagr)
    
    # Remove None values
    return {k: v for k, v in multiples.items() if v is not None}


def compare_with_peers(company_multiples: Dict[str, float],
                       peer_multiples: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Compare company multiples with peer companies.
    
    Args:
        company_multiples: Multiples for the target company
        peer_multiples: Dictionary of peer name -> multiples
        
    Returns:
        DataFrame with comparison
    """
    # Create DataFrame from peer data
    peer_data = []
    for peer_name, multiples in peer_multiples.items():
        row = {'Company': peer_name}
        row.update(multiples)
        peer_data.append(row)
    
    df = pd.DataFrame(peer_data)
    
    # Add industry average
    if df.shape[0] > 0:
        avg_row = {'Company': 'Industry Average'}
        for col in df.columns[1:]:
            numeric_vals = pd.to_numeric(df[col], errors='coerce').dropna()
            if len(numeric_vals) > 0:
                avg_row[col] = round(numeric_vals.mean(), 2)
            else:
                avg_row[col] = None
        df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    
    # Add target company
    target_row = {'Company': 'Target Company'}
    target_row.update(company_multiples)
    df = pd.concat([df, pd.DataFrame([target_row])], ignore_index=True)
    
    return df


def get_typical_peer_multiples(industry: str = 'General') -> Dict[str, Dict[str, float]]:
    """
    Get typical peer multiples by industry (simplified lookup table).
    
    Args:
        industry: Industry name
        
    Returns:
        Dictionary of peer company multiples
    """
    # Simplified industry multiples database
    # In production, this would be fetched from a real database
    industry_data = {
        'Technology': {
            'Peer1': {'P/E': 28.0, 'EV/EBITDA': 18.0, 'P/S': 8.0, 'PEG': 1.5},
            'Peer2': {'P/E': 32.0, 'EV/EBITDA': 20.0, 'P/S': 10.0, 'PEG': 1.8},
            'Peer3': {'P/E': 25.0, 'EV/EBITDA': 16.0, 'P/S': 7.0, 'PEG': 1.3}
        },
        'Finance': {
            'Peer1': {'P/E': 12.0, 'P/B': 1.5, 'EV/EBITDA': 8.0},
            'Peer2': {'P/E': 14.0, 'P/B': 1.8, 'EV/EBITDA': 9.0},
            'Peer3': {'P/E': 10.0, 'P/B': 1.2, 'EV/EBITDA': 7.0}
        },
        'Consumer': {
            'Peer1': {'P/E': 22.0, 'EV/EBITDA': 14.0, 'P/S': 3.0},
            'Peer2': {'P/E': 25.0, 'EV/EBITDA': 16.0, 'P/S': 4.0},
            'Peer3': {'P/E': 20.0, 'EV/EBITDA': 12.0, 'P/S': 2.5}
        },
        'Healthcare': {
            'Peer1': {'P/E': 30.0, 'EV/EBITDA': 20.0, 'P/S': 6.0},
            'Peer2': {'P/E': 35.0, 'EV/EBITDA': 22.0, 'P/S': 7.0},
            'Peer3': {'P/E': 28.0, 'EV/EBITDA': 18.0, 'P/S': 5.0}
        },
        'Energy': {
            'Peer1': {'P/E': 10.0, 'EV/EBITDA': 6.0, 'P/S': 1.5},
            'Peer2': {'P/E': 12.0, 'EV/EBITDA': 7.0, 'P/S': 2.0},
            'Peer3': {'P/E': 8.0, 'EV/EBITDA': 5.0, 'P/S': 1.0}
        },
        'General': {
            'Peer1': {'P/E': 18.0, 'EV/EBITDA': 12.0, 'P/S': 2.5, 'P/B': 2.0},
            'Peer2': {'P/E': 20.0, 'EV/EBITDA': 14.0, 'P/S': 3.0, 'P/B': 2.5},
            'Peer3': {'P/E': 16.0, 'EV/EBITDA': 10.0, 'P/S': 2.0, 'P/B': 1.5}
        }
    }
    
    return industry_data.get(industry, industry_data['General'])


def valuation_summary(multiples: Dict[str, float], 
                      peer_comparison: pd.DataFrame = None) -> str:
    """
    Generate text summary of valuation analysis.
    
    Args:
        multiples: Company's valuation multiples
        peer_comparison: Peer comparison DataFrame
        
    Returns:
        Text summary
    """
    summary = "Valuation Multiples Summary:\n"
    summary += "-" * 30 + "\n"
    
    for multiple, value in multiples.items():
        if value:
            summary += f"{multiple}: {value}\n"
    
    if peer_comparison is not None and not peer_comparison.empty:
        summary += "\nPeer Comparison:\n"
        summary += "-" * 30 + "\n"
        
        # Get industry averages
        avg_row = peer_comparison[peer_comparison['Company'] == 'Industry Average']
        if not avg_row.empty:
            summary += "Industry Averages:\n"
            for col in avg_row.columns[1:]:
                val = avg_row[col].values[0]
                if pd.notna(val):
                    summary += f"  {col}: {val}\n"
    
    return summary
