"""
Profit Analysis Component

Charts and visualizations for profit analysis.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from typing import Dict, List, Optional


def create_historical_chart(
    data: pd.DataFrame,
    show_profit: bool = True,
    show_revenue: bool = True,
    show_price: bool = True
) -> go.Figure:
    """
    Create historical performance chart.
    
    Args:
        data: DataFrame with date, price, revenue, profit columns
        show_profit: Show profit line
        show_revenue: Show revenue line
        show_price: Show price line
        
    Returns:
        Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Revenue & Profit", "Price History"),
        row_heights=[0.6, 0.4]
    )
    
    # Revenue
    if show_revenue and 'revenue' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data['date'] if 'date' in data.columns else data.index,
                y=data['revenue'],
                mode='lines',
                name='Revenue',
                line=dict(color='#3498db', width=2),
                fill='tozeroy',
                fillcolor='rgba(52, 152, 219, 0.2)'
            ),
            row=1, col=1
        )
    
    # Profit
    if show_profit and 'profit' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data['date'] if 'date' in data.columns else data.index,
                y=data['profit'],
                mode='lines',
                name='Profit',
                line=dict(color='#2ecc71', width=2),
                fill='tozeroy',
                fillcolor='rgba(46, 204, 113, 0.2)'
            ),
            row=1, col=1
        )
    
    # Price
    if show_price and 'price' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data['date'] if 'date' in data.columns else data.index,
                y=data['price'],
                mode='lines+markers',
                name='Price',
                line=dict(color='#f39c12', width=2),
                marker=dict(size=4)
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        template="plotly_dark",
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        hovermode="x unified"
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Amount ($)", row=1, col=1)
    fig.update_yaxes(title_text="Price ($)", row=2, col=1)
    
    return fig


def create_category_performance_chart(
    data: pd.DataFrame
) -> go.Figure:
    """
    Create category performance comparison chart.
    
    Args:
        data: DataFrame with category, revenue, profit columns
        
    Returns:
        Plotly figure
    """
    # Aggregate by category
    category_stats = data.groupby('category').agg({
        'revenue': 'sum',
        'profit': 'sum',
        'demand': 'sum'
    }).reset_index()
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=category_stats['category'],
        y=category_stats['revenue'],
        name='Revenue',
        marker_color='#3498db'
    ))
    
    fig.add_trace(go.Bar(
        x=category_stats['category'],
        y=category_stats['profit'],
        name='Profit',
        marker_color='#2ecc71'
    ))
    
    fig.update_layout(
        title="Performance by Category",
        template="plotly_dark",
        height=400,
        barmode='group',
        xaxis_title="Category",
        yaxis_title="Amount ($)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig


def create_strategy_comparison_chart(
    comparison_data: pd.DataFrame
) -> go.Figure:
    """
    Create chart comparing different pricing strategies.
    
    Args:
        comparison_data: DataFrame with strategy comparison results
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    colors = {
        'Static': '#e74c3c',
        'Rule-Based': '#f39c12',
        'ML-Based': '#3498db',
        'RL Agent': '#2ecc71'
    }
    
    for strategy in comparison_data['strategy'].unique():
        strategy_data = comparison_data[comparison_data['strategy'] == strategy]
        color = colors.get(strategy, '#95a5a6')
        
        fig.add_trace(go.Bar(
            x=['Total Profit'],
            y=[strategy_data['total_profit'].values[0]],
            name=strategy,
            marker_color=color,
            text=[f"${strategy_data['total_profit'].values[0]:,.0f}"],
            textposition='auto'
        ))
    
    fig.update_layout(
        title="Strategy Comparison",
        template="plotly_dark",
        height=400,
        barmode='group',
        yaxis_title="Profit ($)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    
    return fig


def create_daily_heatmap(
    data: pd.DataFrame
) -> go.Figure:
    """
    Create heatmap showing performance by day of week and hour.
    
    Args:
        data: DataFrame with day_of_week, profit columns
        
    Returns:
        Plotly figure
    """
    # Aggregate by day of week
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    day_stats = data.groupby('day_of_week').agg({
        'profit': 'mean',
        'demand': 'mean',
        'revenue': 'mean'
    }).reset_index()
    
    day_stats['day_name'] = day_stats['day_of_week'].map(
        lambda x: days[int(x)] if x < len(days) else str(x)
    )
    
    fig = go.Figure(go.Bar(
        x=day_stats['day_name'],
        y=day_stats['profit'],
        marker=dict(
            color=day_stats['profit'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Profit')
        ),
        text=[f'${p:.0f}' for p in day_stats['profit']],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Average Profit by Day of Week",
        template="plotly_dark",
        height=350,
        xaxis_title="Day of Week",
        yaxis_title="Average Profit ($)"
    )
    
    return fig


def create_kpi_cards(
    metrics: Dict[str, float]
) -> None:
    """
    Render KPI cards in Streamlit.
    
    Args:
        metrics: Dictionary with metric values
    """
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "💰 Total Revenue",
            f"${metrics.get('total_revenue', 0):,.2f}",
            delta=f"{metrics.get('revenue_change_pct', 0):+.1f}%" 
                if 'revenue_change_pct' in metrics else None
        )
    
    with col2:
        st.metric(
            "📈 Total Profit",
            f"${metrics.get('total_profit', 0):,.2f}",
            delta=f"{metrics.get('profit_change_pct', 0):+.1f}%"
                if 'profit_change_pct' in metrics else None
        )
    
    with col3:
        st.metric(
            "📦 Total Sales",
            f"{metrics.get('total_sales', 0):,}",
            delta=f"{metrics.get('sales_change_pct', 0):+.1f}%"
                if 'sales_change_pct' in metrics else None
        )
    
    with col4:
        st.metric(
            "💹 Profit Margin",
            f"{metrics.get('profit_margin', 0):.1f}%"
        )


def render_profit_analysis(
    sales_data: pd.DataFrame,
    comparison_data: Optional[pd.DataFrame] = None
):
    """
    Render the profit analysis section in Streamlit.
    
    Args:
        sales_data: Sales history DataFrame
        comparison_data: Optional strategy comparison DataFrame
    """
    st.subheader("📊 Profit Analysis")
    
    # Calculate KPIs
    metrics = {
        'total_revenue': sales_data['revenue'].sum(),
        'total_profit': sales_data['profit'].sum(),
        'total_sales': sales_data['demand'].sum() if 'demand' in sales_data.columns 
            else sales_data['sales'].sum() if 'sales' in sales_data.columns else 0,
        'profit_margin': (
            sales_data['profit'].sum() / sales_data['revenue'].sum() * 100
            if sales_data['revenue'].sum() > 0 else 0
        )
    }
    
    # KPI cards
    create_kpi_cards(metrics)
    
    st.markdown("---")
    
    # Historical performance
    st.markdown("### 📅 Historical Performance")
    
    historical_fig = create_historical_chart(sales_data)
    st.plotly_chart(historical_fig, use_container_width=True)
    
    # Two columns for additional charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Category performance
        if 'category' in sales_data.columns:
            st.markdown("### 🏷️ By Category")
            category_fig = create_category_performance_chart(sales_data)
            st.plotly_chart(category_fig, use_container_width=True)
    
    with col2:
        # Day of week performance
        if 'day_of_week' in sales_data.columns:
            st.markdown("### 📆 By Day of Week")
            dow_fig = create_daily_heatmap(sales_data)
            st.plotly_chart(dow_fig, use_container_width=True)
    
    # Strategy comparison
    if comparison_data is not None and len(comparison_data) > 0:
        st.markdown("---")
        st.markdown("### 🎯 Strategy Comparison")
        
        comparison_fig = create_strategy_comparison_chart(comparison_data)
        st.plotly_chart(comparison_fig, use_container_width=True)
        
        # Comparison table
        st.dataframe(
            comparison_data[[
                'strategy', 'total_revenue', 'total_profit',
                'avg_price', 'profit_margin'
            ]].style.format({
                'total_revenue': '${:,.2f}',
                'total_profit': '${:,.2f}',
                'avg_price': '${:.2f}',
                'profit_margin': '{:.1f}%'
            }),
            use_container_width=True
        )
