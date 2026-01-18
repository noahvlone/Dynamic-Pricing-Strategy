"""
Demand Curve Visualization Component

Interactive Plotly charts for visualizing demand curves.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, Optional, Tuple


def create_demand_curve_chart(
    base_price: float,
    base_demand: float,
    elasticity: float,
    cost: float,
    optimal_price: Optional[float] = None
) -> go.Figure:
    """
    Create an interactive demand curve chart.
    
    Args:
        base_price: Reference price
        base_demand: Reference demand
        elasticity: Price elasticity
        cost: Cost of goods sold
        optimal_price: Optional optimal price to highlight
        
    Returns:
        Plotly figure
    """
    # Generate price range
    prices = np.linspace(cost * 1.05, base_price * 2, 100)
    
    # Calculate demand: Q = Q0 * (P / P0)^E
    demands = base_demand * np.power(prices / base_price, elasticity)
    
    # Calculate revenue and profit
    revenues = prices * demands
    profits = (prices - cost) * demands
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Demand Curve", "Profit Curve"),
        vertical_spacing=0.15,
        row_heights=[0.5, 0.5]
    )
    
    # Demand curve
    fig.add_trace(
        go.Scatter(
            x=prices,
            y=demands,
            mode='lines',
            name='Demand',
            line=dict(color='#3498db', width=3),
            hovertemplate='Price: $%{x:.2f}<br>Demand: %{y:.0f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Current price marker
    current_demand = base_demand * np.power(base_price / base_price, elasticity)
    fig.add_trace(
        go.Scatter(
            x=[base_price],
            y=[current_demand],
            mode='markers',
            name='Current',
            marker=dict(color='#e74c3c', size=15, symbol='circle'),
            hovertemplate='Current Price: $%{x:.2f}<br>Demand: %{y:.0f}<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Profit curve
    fig.add_trace(
        go.Scatter(
            x=prices,
            y=profits,
            mode='lines',
            name='Profit',
            line=dict(color='#2ecc71', width=3),
            hovertemplate='Price: $%{x:.2f}<br>Profit: $%{y:.2f}<extra></extra>'
        ),
        row=2, col=1
    )
    
    # Optimal price marker
    if optimal_price:
        optimal_demand = base_demand * np.power(optimal_price / base_price, elasticity)
        optimal_profit = (optimal_price - cost) * optimal_demand
        
        fig.add_trace(
            go.Scatter(
                x=[optimal_price],
                y=[optimal_demand],
                mode='markers',
                name='Optimal',
                marker=dict(color='#f39c12', size=15, symbol='star'),
                hovertemplate='Optimal Price: $%{x:.2f}<br>Demand: %{y:.0f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=[optimal_price],
                y=[optimal_profit],
                mode='markers',
                name='Max Profit',
                marker=dict(color='#f39c12', size=15, symbol='star'),
                showlegend=False,
                hovertemplate='Optimal Price: $%{x:.2f}<br>Profit: $%{y:.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Add vertical line at optimal price
        fig.add_vline(
            x=optimal_price, line_dash="dash",
            line_color="#f39c12", opacity=0.5,
            row=1, col=1
        )
        fig.add_vline(
            x=optimal_price, line_dash="dash",
            line_color="#f39c12", opacity=0.5,
            row=2, col=1
        )
    
    # Update layout
    fig.update_layout(
        template="plotly_dark",
        height=600,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        hovermode="x unified"
    )
    
    fig.update_xaxes(title_text="Price ($)", row=1, col=1)
    fig.update_xaxes(title_text="Price ($)", row=2, col=1)
    fig.update_yaxes(title_text="Quantity Demanded", row=1, col=1)
    fig.update_yaxes(title_text="Profit ($)", row=2, col=1)
    
    return fig


def create_elasticity_comparison_chart(
    base_price: float,
    base_demand: float,
    cost: float,
    elasticities: Dict[str, float]
) -> go.Figure:
    """
    Create chart comparing demand curves at different elasticities.
    
    Args:
        base_price: Reference price
        base_demand: Reference demand
        cost: Cost of goods sold
        elasticities: Dict mapping labels to elasticity values
        
    Returns:
        Plotly figure
    """
    prices = np.linspace(cost * 1.05, base_price * 2, 100)
    
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set2
    
    for i, (label, elasticity) in enumerate(elasticities.items()):
        demands = base_demand * np.power(prices / base_price, elasticity)
        
        fig.add_trace(
            go.Scatter(
                x=prices,
                y=demands,
                mode='lines',
                name=f'{label} (E={elasticity})',
                line=dict(color=colors[i % len(colors)], width=2),
                hovertemplate=f'{label}<br>Price: $%{{x:.2f}}<br>Demand: %{{y:.0f}}<extra></extra>'
            )
        )
    
    fig.update_layout(
        title="Demand Curves by Elasticity",
        template="plotly_dark",
        height=400,
        xaxis_title="Price ($)",
        yaxis_title="Quantity Demanded",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        hovermode="x unified"
    )
    
    return fig


def create_revenue_profit_curve(
    base_price: float,
    base_demand: float,
    elasticity: float,
    cost: float
) -> go.Figure:
    """
    Create combined revenue and profit curve chart.
    
    Args:
        base_price: Reference price
        base_demand: Reference demand
        elasticity: Price elasticity
        cost: Cost of goods sold
        
    Returns:
        Plotly figure
    """
    prices = np.linspace(cost * 1.05, base_price * 2, 100)
    demands = base_demand * np.power(prices / base_price, elasticity)
    revenues = prices * demands
    profits = (prices - cost) * demands
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=prices,
            y=revenues,
            mode='lines',
            name='Revenue',
            line=dict(color='#3498db', width=3),
            fill='tozeroy',
            fillcolor='rgba(52, 152, 219, 0.2)'
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=prices,
            y=profits,
            mode='lines',
            name='Profit',
            line=dict(color='#2ecc71', width=3),
            fill='tozeroy',
            fillcolor='rgba(46, 204, 113, 0.2)'
        )
    )
    
    # Mark maximum profit point
    max_profit_idx = np.argmax(profits)
    
    fig.add_trace(
        go.Scatter(
            x=[prices[max_profit_idx]],
            y=[profits[max_profit_idx]],
            mode='markers+text',
            name='Max Profit',
            marker=dict(color='#f39c12', size=15),
            text=[f'${profits[max_profit_idx]:.0f}'],
            textposition='top center'
        )
    )
    
    fig.update_layout(
        title="Revenue vs Profit Curves",
        template="plotly_dark",
        height=400,
        xaxis_title="Price ($)",
        yaxis_title="Amount ($)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        hovermode="x unified"
    )
    
    return fig


def render_demand_curve(
    base_price: float,
    base_demand: float,
    elasticity: float,
    cost: float,
    optimal_price: Optional[float] = None
):
    """
    Render the demand curve section in Streamlit.
    
    Args:
        base_price: Reference price
        base_demand: Reference demand
        elasticity: Price elasticity
        cost: Cost of goods sold
        optimal_price: Optional optimal price
    """
    st.subheader("📈 Demand & Profit Curves")
    
    # Main demand curve
    fig = create_demand_curve_chart(
        base_price, base_demand, elasticity, cost, optimal_price
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Elasticity explanation
    with st.expander("ℹ️ Understanding the Curves"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Demand Curve**
            - Shows how quantity demanded changes with price
            - Based on price elasticity formula: Q = Q₀ × (P/P₀)^E
            - Steeper curves indicate more elastic demand
            """)
        
        with col2:
            st.markdown("""
            **Profit Curve**
            - Shows profit at each price point
            - Profit = (Price - Cost) × Demand
            - Peak indicates optimal pricing point
            """)
    
    # Elasticity comparison (optional)
    with st.expander("🔍 Compare Different Elasticities"):
        elasticities = {
            "Highly Elastic": -2.5,
            "Elastic": -1.5,
            "Unit Elastic": -1.0,
            "Inelastic": -0.5
        }
        
        comparison_fig = create_elasticity_comparison_chart(
            base_price, base_demand, cost, elasticities
        )
        st.plotly_chart(comparison_fig, use_container_width=True)
