"""
Price Optimizer UI Component

Interactive controls for price optimization.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from typing import Dict, Optional, Tuple, Any


def create_price_gauge(
    current_price: float,
    optimal_price: float,
    min_price: float,
    max_price: float
) -> go.Figure:
    """
    Create a gauge chart showing current vs optimal price.
    
    Args:
        current_price: Current price
        optimal_price: Optimal price
        min_price: Minimum price
        max_price: Maximum price
        
    Returns:
        Plotly figure
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=optimal_price,
        number={'prefix': "$", 'font': {'size': 40}},
        delta={
            'reference': current_price,
            'relative': True,
            'valueformat': '.1%',
            'increasing': {'color': '#2ecc71'},
            'decreasing': {'color': '#e74c3c'}
        },
        title={'text': "Optimal Price", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [min_price, max_price], 'tickprefix': '$'},
            'bar': {'color': '#3498db'},
            'bgcolor': 'rgba(0,0,0,0)',
            'borderwidth': 2,
            'bordercolor': '#555',
            'steps': [
                {'range': [min_price, current_price * 0.9], 'color': 'rgba(231, 76, 60, 0.3)'},
                {'range': [current_price * 0.9, current_price * 1.1], 'color': 'rgba(241, 196, 15, 0.3)'},
                {'range': [current_price * 1.1, max_price], 'color': 'rgba(46, 204, 113, 0.3)'}
            ],
            'threshold': {
                'line': {'color': '#e74c3c', 'width': 4},
                'thickness': 0.75,
                'value': current_price
            }
        }
    ))
    
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(l=30, r=30, t=50, b=30)
    )
    
    return fig


def create_recommendation_card(
    recommendation: Dict[str, Any]
) -> str:
    """
    Create HTML for recommendation card.
    
    Args:
        recommendation: Recommendation dictionary
        
    Returns:
        HTML string
    """
    action = recommendation['action']
    change_pct = recommendation['change_pct']
    urgency = recommendation['urgency']
    
    if action == 'increase':
        icon = "📈"
        color = "#2ecc71"
    elif action == 'decrease':
        icon = "📉"
        color = "#e74c3c"
    else:
        icon = "➡️"
        color = "#f39c12"
    
    urgency_badge = {
        'high': '<span style="background:#e74c3c;padding:2px 8px;border-radius:10px;font-size:12px;">HIGH</span>',
        'medium': '<span style="background:#f39c12;padding:2px 8px;border-radius:10px;font-size:12px;">MEDIUM</span>',
        'low': '<span style="background:#27ae60;padding:2px 8px;border-radius:10px;font-size:12px;">LOW</span>'
    }
    
    html = f"""
    <div style="background:linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
                padding:20px;border-radius:15px;border:1px solid {color};">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <h3 style="margin:0;color:{color};">{icon} {action.title()} Price</h3>
            {urgency_badge.get(urgency, '')}
        </div>
        <div style="margin-top:15px;">
            <p style="font-size:24px;margin:5px 0;color:white;">
                ${recommendation['current_price']:.2f} → 
                <strong style="color:{color};">${recommendation['optimal_price']:.2f}</strong>
            </p>
            <p style="font-size:16px;color:#aaa;margin:5px 0;">
                Change: <strong style="color:{color};">{change_pct:+.1f}%</strong>
            </p>
        </div>
    </div>
    """
    
    return html


def create_profit_comparison_chart(
    current_profit: float,
    optimal_profit: float
) -> go.Figure:
    """
    Create bar chart comparing current vs optimal profit.
    
    Args:
        current_profit: Current daily profit
        optimal_profit: Optimal daily profit
        
    Returns:
        Plotly figure
    """
    improvement_pct = (optimal_profit - current_profit) / current_profit * 100
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=['Current Strategy', 'Optimal Strategy'],
        y=[current_profit, optimal_profit],
        marker_color=['#e74c3c', '#2ecc71'],
        text=[f'${current_profit:,.0f}', f'${optimal_profit:,.0f}'],
        textposition='auto',
        textfont=dict(size=16)
    ))
    
    # Add improvement annotation
    fig.add_annotation(
        x=1,
        y=optimal_profit * 1.1,
        text=f"+{improvement_pct:.1f}%",
        showarrow=False,
        font=dict(size=20, color='#2ecc71'),
        bgcolor='rgba(46, 204, 113, 0.2)',
        borderpad=4,
        bordercolor='#2ecc71',
        borderwidth=1
    )
    
    fig.update_layout(
        title="Profit Comparison",
        template="plotly_dark",
        height=350,
        yaxis_title="Daily Profit ($)",
        showlegend=False
    )
    
    return fig


def render_optimizer_section(
    current_price: float,
    cost: float,
    base_demand: float,
    elasticity: float,
    optimizer_result: Optional[Dict] = None
):
    """
    Render the price optimizer section in Streamlit.
    
    Args:
        current_price: Current price
        cost: Cost of goods sold
        base_demand: Base demand
        elasticity: Price elasticity
        optimizer_result: Optional pre-computed result
    """
    st.subheader("🎯 Price Optimization")
    
    # Calculate optimal if not provided
    if optimizer_result is None:
        # Simple analytical optimization
        # For constant elasticity: optimal P = C * E / (E + 1) when E < -1
        if elasticity < -1:
            optimal_price = cost * elasticity / (elasticity + 1)
        else:
            # For inelastic demand, just increase price
            optimal_price = current_price * 1.1
        
        # Calculate demands and profits
        current_demand = base_demand * np.power(current_price / current_price, elasticity)
        optimal_demand = base_demand * np.power(optimal_price / current_price, elasticity)
        
        current_profit = (current_price - cost) * current_demand
        optimal_profit = (optimal_price - cost) * optimal_demand
        
        optimizer_result = {
            'optimal_price': optimal_price,
            'expected_demand': optimal_demand,
            'expected_profit': optimal_profit,
            'current_price': current_price,
            'current_profit': current_profit,
            'profit_increase_pct': (optimal_profit - current_profit) / current_profit * 100
        }
    
    # Layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Price gauge
        min_price = cost * 1.1
        max_price = current_price * 2.5
        
        gauge_fig = create_price_gauge(
            current_price,
            optimizer_result['optimal_price'],
            min_price,
            max_price
        )
        st.plotly_chart(gauge_fig, use_container_width=True)
    
    with col2:
        # Recommendation card
        change_pct = (optimizer_result['optimal_price'] - current_price) / current_price * 100
        
        if abs(change_pct) < 5:
            action = 'maintain'
            urgency = 'low'
        elif change_pct > 0:
            action = 'increase'
            urgency = 'high' if change_pct > 15 else 'medium'
        else:
            action = 'decrease'
            urgency = 'high' if change_pct < -15 else 'medium'
        
        recommendation = {
            'action': action,
            'current_price': current_price,
            'optimal_price': optimizer_result['optimal_price'],
            'change_pct': change_pct,
            'urgency': urgency
        }
        
        st.markdown(create_recommendation_card(recommendation), unsafe_allow_html=True)
        
        # Metrics
        st.markdown("---")
        
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        
        with metrics_col1:
            st.metric(
                "Expected Demand",
                f"{optimizer_result['expected_demand']:,.0f}",
                delta=f"{(optimizer_result['expected_demand'] - base_demand) / base_demand * 100:+.1f}%"
            )
        
        with metrics_col2:
            st.metric(
                "Expected Profit",
                f"${optimizer_result['expected_profit']:,.2f}",
                delta=f"{optimizer_result['profit_increase_pct']:+.1f}%"
            )
        
        with metrics_col3:
            margin = (optimizer_result['optimal_price'] - cost) / optimizer_result['optimal_price'] * 100
            st.metric(
                "Profit Margin",
                f"{margin:.1f}%"
            )
    
    # Profit comparison chart
    st.markdown("---")
    
    comparison_fig = create_profit_comparison_chart(
        optimizer_result['current_profit'],
        optimizer_result['expected_profit']
    )
    st.plotly_chart(comparison_fig, use_container_width=True)
