"""
AI Insights Module
Generates automated financial analysis insights and investment recommendations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def analyze_financial_strength(data: Dict[str, pd.DataFrame], 
                                ratios: Dict[str, Dict[str, float]]) -> Dict[str, any]:
    """
    Analyze overall financial strength of the company.
    
    Args:
        data: Dictionary containing financial statements
        ratios: Calculated financial ratios
        
    Returns:
        Dictionary with strengths, weaknesses, and scores
    """
    result = {
        'strengths': [],
        'weaknesses': [],
        'score': 0,
        'max_score': 10
    }
    
    score = 0
    
    # Profitability Analysis
    profitability = ratios.get('Profitability', {})
    
    roe = profitability.get('ROE (%)', 0)
    if roe > 20:
        result['strengths'].append(f'Excellent ROE of {roe}% - Strong shareholder returns')
        score += 2
    elif roe > 15:
        result['strengths'].append(f'Good ROE of {roe}% - Above average returns')
        score += 1.5
    elif roe > 10:
        result['strengths'].append(f'Moderate ROE of {roe}% - Acceptable returns')
        score += 1
    else:
        result['weaknesses'].append(f'Low ROE of {roe}% - Below average returns')
    
    net_margin = profitability.get('Net Profit Margin (%)', 0)
    if net_margin > 15:
        result['strengths'].append(f'Strong net margin of {net_margin}% - Good pricing power')
        score += 1.5
    elif net_margin > 8:
        result['strengths'].append(f'Decent net margin of {net_margin}%')
        score += 1
    else:
        result['weaknesses'].append(f'Thin net margin of {net_margin}% - Limited pricing power')
    
    # Liquidity Analysis
    liquidity = ratios.get('Liquidity', {})
    
    current_ratio = liquidity.get('Current Ratio', 0)
    if current_ratio > 2:
        result['strengths'].append(f'Strong current ratio of {current_ratio} - Excellent liquidity')
        score += 1
    elif current_ratio > 1.5:
        result['strengths'].append(f'Adequate current ratio of {current_ratio}')
        score += 0.5
    elif current_ratio < 1:
        result['weaknesses'].append(f'Weak current ratio of {current_ratio} - Potential liquidity concerns')
    
    # Leverage Analysis
    leverage = ratios.get('Leverage', {})
    
    debt_equity = leverage.get('Debt/Equity', 0)
    if debt_equity < 0.5:
        result['strengths'].append(f'Conservative debt/equity of {debt_equity} - Low financial risk')
        score += 1.5
    elif debt_equity < 1:
        result['strengths'].append(f'Moderate debt/equity of {debt_equity}')
        score += 1
    elif debt_equity > 2:
        result['weaknesses'].append(f'High debt/equity of {debt_equity} - Elevated financial risk')
    
    interest_coverage = leverage.get('Interest Coverage', 0)
    if interest_coverage > 5:
        result['strengths'].append(f'Strong interest coverage of {interest_coverage}x')
        score += 1
    elif interest_coverage < 2:
        result['weaknesses'].append(f'Weak interest coverage of {interest_coverage}x - Debt servicing concern')
    
    # Efficiency Analysis
    efficiency = ratios.get('Efficiency', {})
    
    asset_turnover = efficiency.get('Asset Turnover', 0)
    if asset_turnover > 1.5:
        result['strengths'].append(f'Efficient asset turnover of {asset_turnover}x')
        score += 1
    elif asset_turnover < 0.5:
        result['weaknesses'].append(f'Low asset turnover of {asset_turnover}x - Inefficient asset utilization')
    
    result['score'] = round(score, 1)
    
    return result


def analyze_growth_trends(data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
    """
    Analyze historical growth trends.
    
    Args:
        data: Dictionary containing financial statements
        
    Returns:
        Dictionary with growth analysis
    """
    income = data.get('income_statement', pd.DataFrame())
    
    result = {
        'revenue_cagr': 0,
        'profit_cagr': 0,
        'trend': 'STABLE',
        'insights': []
    }
    
    if income.empty:
        return result
    
    numeric_cols = income.select_dtypes(include=[np.number]).columns
    
    if len(numeric_cols) < 2:
        return result
    
    def get_series(keyword):
        row = income[income.iloc[:, 0].str.lower().str.contains(keyword.lower())]
        if not row.empty:
            values = row[numeric_cols].iloc[0].values.astype(float)
            return values
        return []
    
    # Revenue CAGR
    revenue = get_series('revenue')
    if len(revenue) >= 2 and revenue[0] > 0:
        cagr = ((revenue[-1] / revenue[0]) ** (1/(len(revenue)-1))) - 1
        result['revenue_cagr'] = round(cagr * 100, 2)
        
        if cagr > 0.20:
            result['insights'].append(f'Exceptional revenue growth - {cagr*100:.1f}% CAGR')
            result['trend'] = 'GROWTH'
        elif cagr > 0.10:
            result['insights'].append(f'Solid revenue growth - {cagr*100:.1f}% CAGR')
            result['trend'] = 'GROWTH'
        elif cagr > 0:
            result['insights'].append(f'Modest revenue growth - {cagr*100:.1f}% CAGR')
        else:
            result['insights'].append(f'Revenue decline - {cagr*100:.1f}% CAGR')
            result['trend'] = 'DECLINE'
    
    # Profit CAGR
    profit = get_series('net profit')
    if len(profit) >= 2 and profit[0] > 0:
        cagr = ((profit[-1] / profit[0]) ** (1/(len(profit)-1))) - 1
        result['profit_cagr'] = round(cagr * 100, 2)
        
        if cagr > result['revenue_cagr']:
            result['insights'].append('Profit growing faster than revenue - Operating leverage improving')
        elif cagr < result['revenue_cagr']:
            result['insights'].append('Profit lagging revenue growth - Margin pressure')
    
    return result


def generate_investment_recommendation(dcf_result: Dict,
                                        ratios: Dict,
                                        risk_analysis: Dict,
                                        current_price: float = None) -> Dict[str, any]:
    """
    Generate overall investment recommendation.
    
    Args:
        dcf_result: DCF valuation results
        ratios: Financial ratios
        risk_analysis: Risk analysis results
        current_price: Current stock price
        
    Returns:
        Dictionary with recommendation
    """
    result = {
        'recommendation': 'HOLD',
        'confidence': 'MEDIUM',
        'target_price': 0,
        'upside_downside': 0,
        'reasoning': [],
        'key_risks': [],
        'key_opportunities': []
    }
    
    # DCF-based recommendation
    if dcf_result and 'valuation_summary' in dcf_result and dcf_result['valuation_summary']:
        vs = dcf_result['valuation_summary']
        intrinsic_value = vs.get('intrinsic_value', 0)
        result['target_price'] = intrinsic_value
        
        if current_price and current_price > 0:
            upside = ((intrinsic_value - current_price) / current_price) * 100
            result['upside_downside'] = round(upside, 2)
            
            if upside > 30:
                result['recommendation'] = 'STRONG BUY'
                result['confidence'] = 'HIGH'
                result['reasoning'].append(f'Significantly undervalued - {upside:.1f}% upside to intrinsic value')
            elif upside > 15:
                result['recommendation'] = 'BUY'
                result['confidence'] = 'MEDIUM'
                result['reasoning'].append(f'Undervalued - {upside:.1f}% upside potential')
            elif upside < -30:
                result['recommendation'] = 'STRONG SELL'
                result['confidence'] = 'HIGH'
                result['reasoning'].append(f'Significantly overvalued - {abs(upside):.1f}% downside risk')
            elif upside < -15:
                result['recommendation'] = 'SELL'
                result['confidence'] = 'MEDIUM'
                result['reasoning'].append(f'Overvalued - {abs(upside):.1f}% downside risk')
            else:
                result['reasoning'].append(f'Fairly valued - {upside:.1f}% from intrinsic value')
    
    # Adjust based on risk
    if risk_analysis:
        altman = risk_analysis.get('altman_z_public', {})
        if altman.get('risk_level') == 'HIGH':
            if result['recommendation'] in ['BUY', 'STRONG BUY']:
                result['recommendation'] = 'HOLD'
                result['confidence'] = 'LOW'
            result['key_risks'].append('High bankruptcy risk per Altman Z-Score')
        
        piotroski = risk_analysis.get('piotroski_f_score', {})
        if piotroski.get('strength') == 'WEAK':
            result['key_risks'].append('Weak financial strength per Piotroski F-Score')
        elif piotroski.get('strength') == 'STRONG':
            result['key_opportunities'].append('Strong financial health supports growth')
    
    # Add ratio-based insights
    if ratios:
        profitability = ratios.get('Profitability', {})
        if profitability.get('ROE (%)', 0) > 20:
            result['key_opportunities'].append('High ROE indicates efficient capital allocation')
        
        leverage = ratios.get('Leverage', {})
        if leverage.get('Debt/Equity', 0) > 2:
            result['key_risks'].append('High leverage increases financial risk')
    
    return result


def generate_ai_insights(data: Dict[str, pd.DataFrame],
                         ratios: Dict[str, Dict[str, float]],
                         dcf_result: Dict,
                         risk_analysis: Dict,
                         forecast: Dict,
                         current_price: float = None) -> Dict[str, any]:
    """
    Generate comprehensive AI-powered investment insights.
    
    Args:
        data: Financial statements
        ratios: Calculated ratios
        dcf_result: DCF valuation
        risk_analysis: Risk metrics
        forecast: Forecast data
        current_price: Current stock price
        
    Returns:
        Complete insights dictionary
    """
    insights = {
        'executive_summary': '',
        'strengths': [],
        'weaknesses': [],
        'opportunities': [],
        'risks': [],
        'investment_recommendation': {},
        'valuation_assessment': '',
        'growth_outlook': '',
        'financial_health': ''
    }
    
    # Analyze financial strength
    strength_analysis = analyze_financial_strength(data, ratios)
    insights['strengths'] = strength_analysis['strengths']
    insights['weaknesses'] = strength_analysis['weaknesses']
    
    # Analyze growth trends
    growth_analysis = analyze_growth_trends(data)
    insights['growth_outlook'] = f"Revenue CAGR: {growth_analysis['revenue_cagr']}%, Profit CAGR: {growth_analysis['profit_cagr']}%. Trend: {growth_analysis['trend']}"
    
    for insight in growth_analysis['insights']:
        if 'growth' in insight.lower() or 'growing' in insight.lower():
            insights['opportunities'].append(insight)
        else:
            insights['risks'].append(insight)
    
    # Investment recommendation
    recommendation = generate_investment_recommendation(
        dcf_result, ratios, risk_analysis, current_price
    )
    insights['investment_recommendation'] = recommendation
    
    # Valuation assessment
    if dcf_result and 'valuation_summary' in dcf_result and dcf_result['valuation_summary']:
        vs = dcf_result['valuation_summary']
        iv = vs.get('intrinsic_value', 0)
        cp = vs.get('current_price', current_price)
        
        if cp and cp > 0:
            discount = ((iv - cp) / cp) * 100
            if discount > 20:
                insights['valuation_assessment'] = f"Stock appears UNDervalued by ~{discount:.1f}% based on DCF analysis"
            elif discount < -20:
                insights['valuation_assessment'] = f"Stock appears OVERvalued by ~{abs(discount):.1f}% based on DCF analysis"
            else:
                insights['valuation_assessment'] = f"Stock appears FAIRLY valued (~{discount:.1f}% from intrinsic value)"
    
    # Financial health summary
    if risk_analysis:
        altman = risk_analysis.get('altman_z_public', {})
        piotroski = risk_analysis.get('piotroski_f_score', {})
        
        z_score = altman.get('z_score', 0)
        f_score = piotroski.get('f_score', 0)
        
        if z_score > 2.99 and f_score >= 6:
            insights['financial_health'] = "EXCELLENT - Strong balance sheet with low bankruptcy risk"
        elif z_score > 1.81 and f_score >= 4:
            insights['financial_health'] = "GOOD - Adequate financial stability"
        else:
            insights['financial_health'] = "CONCERNING - Monitor financial metrics closely"
    
    # Generate executive summary
    summary_parts = []
    
    rec = recommendation.get('recommendation', 'HOLD')
    summary_parts.append(f"Investment Rating: {rec}")
    
    if insights['valuation_assessment']:
        summary_parts.append(insights['valuation_assessment'])
    
    if insights['financial_health']:
        summary_parts.append(f"Financial Health: {insights['financial_health']}")
    
    if strength_analysis['score'] >= 7:
        summary_parts.append("Company demonstrates strong fundamentals")
    elif strength_analysis['score'] >= 4:
        summary_parts.append("Company shows moderate fundamentals with room for improvement")
    else:
        summary_parts.append("Company faces fundamental challenges")
    
    insights['executive_summary'] = ". ".join(summary_parts) + "."
    
    return insights


def format_insights_for_display(insights: Dict[str, any]) -> str:
    """
    Format insights for display in the UI.
    
    Args:
        insights: AI insights dictionary
        
    Returns:
        Formatted text string
    """
    output = []
    
    output.append("📊 AI INVESTMENT ANALYSIS")
    output.append("=" * 50)
    output.append("")
    
    output.append("📝 EXECUTIVE SUMMARY")
    output.append("-" * 30)
    output.append(insights.get('executive_summary', 'N/A'))
    output.append("")
    
    output.append("💪 STRENGTHS")
    output.append("-" * 30)
    for s in insights.get('strengths', []):
        output.append(f"✓ {s}")
    output.append("")
    
    output.append("⚠️ WEAKNESSES")
    output.append("-" * 30)
    for w in insights.get('weaknesses', []):
        output.append(f"✗ {w}")
    output.append("")
    
    output.append("🚀 OPPORTUNITIES")
    output.append("-" * 30)
    for o in insights.get('opportunities', []):
        output.append(f"➤ {o}")
    output.append("")
    
    output.append("⚡ RISKS")
    output.append("-" * 30)
    for r in insights.get('risks', []):
        output.append(f"⚠ {r}")
    output.append("")
    
    output.append("📈 VALUATION ASSESSMENT")
    output.append("-" * 30)
    output.append(insights.get('valuation_assessment', 'N/A'))
    output.append("")
    
    output.append("💰 FINANCIAL HEALTH")
    output.append("-" * 30)
    output.append(insights.get('financial_health', 'N/A'))
    output.append("")
    
    rec = insights.get('investment_recommendation', {})
    output.append("🎯 INVESTMENT RECOMMENDATION")
    output.append("-" * 30)
    output.append(f"Rating: {rec.get('recommendation', 'N/A')}")
    output.append(f"Confidence: {rec.get('confidence', 'N/A')}")
    output.append(f"Target Price: ₹{rec.get('target_price', 'N/A')}")
    upside = rec.get('upside_downside', 0)
    if upside > 0:
        output.append(f"Upside: +{upside}%")
    else:
        output.append(f"Downside: {upside}%")
    
    return "\n".join(output)
