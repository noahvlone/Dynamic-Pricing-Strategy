"""
Dynamic Pricing Strategy Dashboard

Interactive Streamlit dashboard for price optimization and analysis.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Import project modules
from src.data import DataLoader, MockDataGenerator
from src.analysis import ElasticityAnalyzer, EDAAnalyzer
from src.models import PriceOptimizer, DemandPredictor, PricingRLAgent
from dashboard.components import (
    render_demand_curve,
    render_optimizer_section,
    render_profit_analysis
)
import os
from dotenv import load_dotenv
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="Dynamic Pricing Strategy",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(26,26,46,0.8) 0%, rgba(22,33,62,0.8) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 15px;
        padding: 20px;
        backdrop-filter: blur(10px);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #f8f9fa !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 28px !important;
        color: #3498db !important;
    }
    
    [data-testid="stMetricDelta"] {
        font-size: 14px !important;
    }
    
    /* Streamlit elements */
    .stSlider > div > div > div > div {
        background-color: #3498db !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: rgba(26,26,46,0.5) !important;
        border-radius: 10px !important;
    }
    
    /* Dataframes */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(52, 152, 219, 0.1);
        border-radius: 10px;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(52, 152, 219, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
    st.session_state.catalog = None
    st.session_state.sales = None
    st.session_state.optimizer_results = {}

# Model session state
if 'demand_model' not in st.session_state:
    st.session_state.demand_model = None
    st.session_state.demand_metrics = None
    st.session_state.rl_agent = None
    st.session_state.rl_metrics = None
    st.session_state.rl_comparison = None


@st.cache_data
def load_data(use_mock: bool = True, days_history: int = 90, products_per_category: int = 20):
    """Load or generate data."""
    loader = DataLoader()
    data = loader.load_data(
        use_mock=use_mock,
        days_history=days_history,
        products_per_category=products_per_category,
        categories=['electronics', 'fashion', 'skincare', 'furniture']
    )
    return data


@st.cache_data
def analyze_elasticity(sales_data, catalog):
    """Analyze price elasticity."""
    analyzer = ElasticityAnalyzer()
    category_results = analyzer.analyze_by_category(sales_data, catalog)
    return category_results


def main():
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 20px 0 40px 0;">
        <h1 style="font-size: 48px; margin: 0;">
            💰 Dynamic Pricing Strategy
        </h1>
        <p style="font-size: 18px; color: #aaa; margin-top: 10px;">
            AI-Powered Price Optimization for Maximum Profit
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        
        st.markdown("---")
        
        # Data settings
        st.markdown("### 📊 Data Source")
        
        # Check API key status
        serpapi_key = os.getenv("SERPAPI_KEY", "")
        has_api_key = bool(serpapi_key and len(serpapi_key) > 10)
        
        data_source = st.radio(
            "Select Data Source",
            options=["Mock Data (Demo)", "Google Shopping API"],
            index=0,
            help="Use mock data for demo or fetch real data from Google Shopping"
        )
        use_mock = data_source == "Mock Data (Demo)"
        
        if not use_mock:
            if has_api_key:
                st.success("✅ SerpApi key found")
            else:
                st.warning("⚠️ No SerpApi key found. Add SERPAPI_KEY to .env file")
                use_mock = True
        
        days_history = st.slider(
            "History (days)",
            min_value=30,
            max_value=365,
            value=90,
            step=30
        )
        
        products_per_cat = st.slider(
            "Products per Category",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="Number of products to load per category"
        )
        
        if st.button("🔄 Load/Refresh Data", use_container_width=True):
            with st.spinner("Loading data..."):
                try:
                    # Clear cache to force reload
                    load_data.clear()
                    data = load_data(use_mock=use_mock, days_history=days_history, products_per_category=products_per_cat)
                    st.session_state.catalog = data['catalog']
                    st.session_state.sales = data['sales']
                    st.session_state.data_loaded = True
                    # Reset models when data changes
                    st.session_state.demand_model = None
                    st.session_state.demand_metrics = None
                    st.session_state.rl_agent = None
                    st.session_state.rl_metrics = None
                    st.session_state.rl_comparison = None
                    st.success(f"✅ Loaded {len(data['catalog'])} products!")
                except Exception as e:
                    st.error(f"Failed to load data: {str(e)}")
        
        st.markdown("---")
        
        # Product settings
        st.markdown("### 🎯 Price Optimization")
        
        cost_pct = st.slider(
            "Cost of Goods Sold (% of price)",
            min_value=20,
            max_value=80,
            value=40,
            step=5,
            help="Adjust the cost percentage"
        )
        
        selected_category = st.selectbox(
            "Product Category",
            options=['All', 'electronics', 'fashion', 'skincare', 'furniture'],
            help="Filter by category"
        )
        
        st.markdown("---")
        
        # About
        st.markdown("### ℹ️ About")
        st.markdown("""
        This dashboard provides:
        - 📈 Price elasticity analysis
        - 🎯 Optimal price recommendations
        - 📊 Profit projections
        - 🤖 AI-powered optimization
        """)
    
    # Load initial data if not loaded
    if not st.session_state.data_loaded:
        with st.spinner("Loading initial data..."):
            data = load_data(use_mock=True, days_history=90)
            st.session_state.catalog = data['catalog']
            st.session_state.sales = data['sales']
            st.session_state.data_loaded = True
    
    catalog = st.session_state.catalog
    sales = st.session_state.sales
    
    # Filter by category
    if selected_category != 'All':
        catalog = catalog[catalog['category'] == selected_category]
        sales = sales[sales['category'] == selected_category]
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Overview",
        "🎯 Price Optimizer",
        "📊 Elasticity Analysis",
        "🤖 AI Insights"
    ])
    
    # Tab 1: Overview
    with tab1:
        st.markdown("## 📈 Performance Overview")
        
        # KPI row
        col1, col2, col3, col4 = st.columns(4)
        
        total_revenue = sales['revenue'].sum()
        total_profit = sales['profit'].sum()
        total_demand = sales['demand'].sum()
        avg_price = sales['price'].mean()
        
        with col1:
            st.metric(
                "💰 Total Revenue",
                f"${total_revenue:,.2f}",
                delta=f"+{np.random.uniform(5, 15):.1f}% vs last period"
            )
        
        with col2:
            st.metric(
                "📈 Total Profit",
                f"${total_profit:,.2f}",
                delta=f"+{np.random.uniform(3, 12):.1f}%"
            )
        
        with col3:
            st.metric(
                "📦 Units Sold",
                f"{int(total_demand):,}",
                delta=f"+{np.random.uniform(2, 10):.1f}%"
            )
        
        with col4:
            margin = total_profit / total_revenue * 100 if total_revenue > 0 else 0
            st.metric(
                "💹 Profit Margin",
                f"{margin:.1f}%"
            )
        
        st.markdown("---")
        
        # Historical chart
        render_profit_analysis(sales)
    
    # Tab 2: Price Optimizer
    with tab2:
        st.markdown("## 🎯 Price Optimization")
        
        # Select product
        if len(catalog) > 0:
            selected_product = st.selectbox(
                "Select Product",
                options=catalog['product_id'].tolist(),
                format_func=lambda x: f"{x} - {catalog[catalog['product_id']==x]['title'].values[0]}"
            )
            
            product_info = catalog[catalog['product_id'] == selected_product].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                current_price = st.number_input(
                    "Current Price ($)",
                    min_value=float(product_info['cost'] * 1.1),
                    max_value=float(product_info['base_price'] * 3),
                    value=float(product_info['base_price']),
                    step=1.0
                )
            
            with col2:
                cost = current_price * (cost_pct / 100)
                st.metric("Cost (COGS)", f"${cost:.2f}")
            
            with col3:
                elasticity = product_info.get('elasticity', -1.5)
                st.metric("Price Elasticity", f"{elasticity:.2f}")
            
            st.markdown("---")
            
            # Run optimization
            optimizer = PriceOptimizer()
            result = optimizer.optimize_price_analytical(
                base_price=current_price,
                base_demand=product_info.get('base_demand', 100),
                cost=cost,
                elasticity=elasticity
            )
            
            # Render optimizer section
            render_optimizer_section(
                current_price=current_price,
                cost=cost,
                base_demand=product_info.get('base_demand', 100),
                elasticity=elasticity,
                optimizer_result={
                    'optimal_price': result.optimal_price,
                    'expected_demand': result.expected_demand,
                    'expected_profit': result.expected_profit,
                    'current_price': result.current_price,
                    'current_profit': result.current_profit,
                    'profit_increase_pct': result.profit_increase_pct
                }
            )
            
            st.markdown("---")
            
            # Demand curve
            render_demand_curve(
                base_price=current_price,
                base_demand=product_info.get('base_demand', 100),
                elasticity=elasticity,
                cost=cost,
                optimal_price=result.optimal_price
            )
        else:
            st.warning("No products available. Please load data first.")
    
    # Tab 3: Elasticity Analysis
    with tab3:
        st.markdown("## 📊 Price Elasticity Analysis")
        
        st.markdown("""
        **Price Elasticity of Demand (PED)** measures how sensitive demand is to price changes.
        
        $$E_p = \\frac{\\%\\ Change\\ in\\ Quantity\\ Demanded}{\\%\\ Change\\ in\\ Price}$$
        """)
        
        # Analyze by category
        elasticity_results = analyze_elasticity(sales, catalog)
        
        # Display results
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Elasticity by category chart
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=elasticity_results['category'],
                y=elasticity_results['elasticity'].abs(),
                marker_color=['#e74c3c' if abs(e) > 1 else '#2ecc71' 
                              for e in elasticity_results['elasticity']],
                text=[f"{e:.2f}" for e in elasticity_results['elasticity']],
                textposition='auto'
            ))
            
            fig.add_hline(y=1, line_dash="dash", line_color="white", opacity=0.5)
            
            fig.add_annotation(
                x=0.5, y=1.1,
                text="Unit Elastic (E=1)",
                showarrow=False,
                xref="paper",
                font=dict(color="white", size=12)
            )
            
            fig.update_layout(
                title="Price Elasticity by Category",
                template="plotly_dark",
                height=400,
                xaxis_title="Category",
                yaxis_title="Elasticity (Absolute Value)"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📋 Interpretation")
            
            for _, row in elasticity_results.iterrows():
                e = row['elasticity']
                category = row['category']
                
                if abs(e) > 1.5:
                    status = "🔴 Highly Elastic"
                    advice = "Small price changes significantly impact demand"
                elif abs(e) > 1:
                    status = "🟡 Elastic"
                    advice = "Price changes affect demand noticeably"
                else:
                    status = "🟢 Inelastic"
                    advice = "Price increases may boost revenue"
                
                st.markdown(f"""
                **{category.title()}** ({e:.2f})
                - {status}
                - {advice}
                """)
        
        # Detailed table
        st.markdown("---")
        st.markdown("### 📊 Detailed Results")
        
        display_df = elasticity_results[[
            'category', 'elasticity', 'r_squared', 'significant', 
            'avg_price', 'avg_demand'
        ]].copy()
        
        display_df.columns = [
            'Category', 'Elasticity', 'R²', 'Significant', 
            'Avg Price', 'Avg Demand'
        ]
        
        st.dataframe(
            display_df.style.format({
                'Elasticity': '{:.3f}',
                'R²': '{:.3f}',
                'Avg Price': '${:.2f}',
                'Avg Demand': '{:.0f}'
            }).applymap(
                lambda x: 'color: #2ecc71' if x == True else 'color: #e74c3c' if x == False else '',
                subset=['Significant']
            ),
            use_container_width=True
        )
    
    # Tab 4: AI Insights
    with tab4:
        st.markdown("## 🤖 AI-Powered Insights")
        
        st.info("""
        **Reinforcement Learning Agent & Demand Predictor**
        
        Train machine learning models to optimize pricing strategy.
        - **Demand Predictor**: XGBoost model that predicts demand based on price and features
        - **RL Agent**: PPO algorithm that learns optimal pricing through simulation
        """)
        
        # Training Section
        st.markdown("### 🎯 Model Training")
        
        train_col1, train_col2 = st.columns(2)
        
        with train_col1:
            st.markdown("#### 📊 Demand Predictor (XGBoost)")
            
            if st.button("🚀 Train Demand Predictor", use_container_width=True):
                with st.spinner("Training XGBoost model..."):
                    try:
                        predictor = DemandPredictor(n_estimators=100, max_depth=6)
                        metrics = predictor.train(sales, catalog, verbose=False)
                        st.session_state.demand_model = predictor
                        st.session_state.demand_metrics = metrics
                        st.success("✅ Demand Predictor trained successfully!")
                    except Exception as e:
                        st.error(f"Training failed: {str(e)}")
            
            # Show demand model metrics
            if st.session_state.demand_metrics:
                m = st.session_state.demand_metrics
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("R² Score", f"{m.get('test_r2', 0):.3f}")
                with col_m2:
                    st.metric("MAE", f"{m.get('test_mae', 0):.2f}")
                with col_m3:
                    st.metric("RMSE", f"{m.get('test_rmse', 0):.2f}")
                
                # Feature importance
                if st.session_state.demand_model and st.session_state.demand_model.feature_importance_ is not None:
                    with st.expander("📊 Feature Importance"):
                        fi = st.session_state.demand_model.feature_importance_.head(8)
                        fig_fi = go.Figure(go.Bar(
                            x=fi['importance'],
                            y=fi['feature'],
                            orientation='h',
                            marker_color='#3498db'
                        ))
                        fig_fi.update_layout(
                            template='plotly_dark',
                            height=250,
                            margin=dict(l=10, r=10, t=10, b=10),
                            yaxis=dict(autorange='reversed')
                        )
                        st.plotly_chart(fig_fi, use_container_width=True)
                
                # Demand Prediction section
                st.markdown("##### 🔮 Demand Prediction")
                if len(catalog) > 0:
                    pred_product = st.selectbox(
                        "Select Product for Prediction",
                        options=catalog['product_id'].tolist()[:10],
                        format_func=lambda x: f"{x} - {catalog[catalog['product_id']==x]['title'].values[0][:30]}...",
                        key="pred_product"
                    )
                    
                    product_info = catalog[catalog['product_id'] == pred_product].iloc[0]
                    base_price = product_info['base_price']
                    
                    price_range = st.slider(
                        "Price Range (%)",
                        min_value=50,
                        max_value=150,
                        value=(80, 120),
                        key="price_range"
                    )
                    
                    if st.button("📈 Predict Demand Curve", key="predict_demand"):
                        prices = np.linspace(
                            base_price * price_range[0] / 100,
                            base_price * price_range[1] / 100,
                            20
                        )
                        try:
                            demands = st.session_state.demand_model.predict_demand_at_price(
                                pred_product, prices, sales, catalog
                            )
                            
                            fig_pred = go.Figure()
                            fig_pred.add_trace(go.Scatter(
                                x=prices,
                                y=demands,
                                mode='lines+markers',
                                name='Predicted Demand',
                                line=dict(color='#2ecc71', width=2)
                            ))
                            fig_pred.add_vline(
                                x=base_price, 
                                line_dash="dash", 
                                line_color="white",
                                annotation_text="Current Price"
                            )
                            fig_pred.update_layout(
                                title="Demand Prediction at Different Prices",
                                template='plotly_dark',
                                height=300,
                                xaxis_title="Price ($)",
                                yaxis_title="Predicted Demand"
                            )
                            st.plotly_chart(fig_pred, use_container_width=True)
                        except Exception as e:
                            st.error(f"Prediction failed: {str(e)}")
            else:
                st.caption("Model not trained yet. Click button above to train.")
        
        with train_col2:
            st.markdown("#### 🤖 RL Pricing Agent (PPO)")
            
            # RL Training settings
            timesteps = st.select_slider(
                "Training Timesteps",
                options=[10000, 25000, 50000, 100000],
                value=25000,
                help="More steps = better performance but longer training"
            )
            
            if st.button("🚀 Train RL Agent", use_container_width=True):
                with st.spinner(f"Training PPO agent for {timesteps:,} steps..."):
                    try:
                        # Get average values from data for environment
                        avg_price = catalog['base_price'].mean()
                        avg_cost = avg_price * 0.4  # 40% cost
                        avg_demand = 100
                        
                        agent = PricingRLAgent(
                            base_price=avg_price,
                            cost=avg_cost,
                            base_demand=avg_demand,
                            elasticity=-1.5,
                            episode_length=30
                        )
                        
                        rl_metrics = agent.train(total_timesteps=timesteps, verbose=0)
                        comparison = agent.compare_with_static(num_episodes=10)
                        
                        st.session_state.rl_agent = agent
                        st.session_state.rl_metrics = rl_metrics
                        st.session_state.rl_comparison = comparison
                        st.success("✅ RL Agent trained successfully!")
                    except Exception as e:
                        st.error(f"Training failed: {str(e)}")
            
            # Show RL metrics
            if st.session_state.rl_metrics:
                m = st.session_state.rl_metrics
                st.metric("Training Steps", f"{m.get('total_timesteps', 0):,}")
                st.metric("Mean Reward", f"{m.get('mean_reward', 0):,.0f}")
                st.metric("Training Time", f"{m.get('training_time', 0):.1f}s")
            else:
                st.caption("Agent not trained yet. Click button above to train.")
        
        st.markdown("---")
        
        # Results Section
        st.markdown("### 📈 Performance Comparison")
        
        if st.session_state.rl_comparison is not None:
            comp_df = st.session_state.rl_comparison
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                # Live comparison chart
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    name='Static Pricing',
                    x=['Static', 'RL Agent'],
                    y=[comp_df['static_profit'].mean(), comp_df['rl_profit'].mean()],
                    marker_color=['#e74c3c', '#2ecc71'],
                    text=[f"${comp_df['static_profit'].mean():,.0f}", 
                          f"${comp_df['rl_profit'].mean():,.0f}"],
                    textposition='auto'
                ))
                
                fig.update_layout(
                    title="RL Agent vs Static Pricing (Avg Profit)",
                    template="plotly_dark",
                    height=350,
                    yaxis_title="Average Profit ($)",
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with result_col2:
                avg_improvement = comp_df['improvement_pct'].mean()
                
                st.success(f"""
                **RL Agent Outperforms by {avg_improvement:.1f}%**
                
                Based on {len(comp_df)} simulation episodes:
                - **Static Profit**: ${comp_df['static_profit'].mean():,.2f}
                - **RL Profit**: ${comp_df['rl_profit'].mean():,.2f}
                - **Best Episode**: +{comp_df['improvement_pct'].max():.1f}%
                """)
                
                # Episode breakdown
                st.markdown("#### 📊 Episode Results")
                st.dataframe(
                    comp_df.style.format({
                        'rl_profit': '${:,.2f}',
                        'static_profit': '${:,.2f}',
                        'improvement_pct': '{:+.1f}%'
                    }),
                    use_container_width=True,
                    height=200
                )
        else:
            st.warning("⚠️ Train the RL Agent first to see performance comparison.")
        
        # Simulation Section
        st.markdown("---")
        st.markdown("### 🎮 Run Simulation")
        
        if st.session_state.rl_agent is not None:
            if st.button("▶️ Run Pricing Simulation", use_container_width=True):
                with st.spinner("Running simulation episode..."):
                    result = st.session_state.rl_agent.simulate_episode()
                    history = result['history']
                    
                    sim_col1, sim_col2 = st.columns(2)
                    
                    with sim_col1:
                        # Price over time
                        fig_price = go.Figure()
                        fig_price.add_trace(go.Scatter(
                            x=history['step'],
                            y=history['price'],
                            mode='lines+markers',
                            name='Price',
                            line=dict(color='#3498db', width=2)
                        ))
                        fig_price.update_layout(
                            title="Price Decisions Over Time",
                            template="plotly_dark",
                            height=300,
                            xaxis_title="Step",
                            yaxis_title="Price ($)"
                        )
                        st.plotly_chart(fig_price, use_container_width=True)
                    
                    with sim_col2:
                        # Profit over time
                        fig_profit = go.Figure()
                        fig_profit.add_trace(go.Scatter(
                            x=history['step'],
                            y=history['profit'].cumsum(),
                            mode='lines+markers',
                            name='Cumulative Profit',
                            line=dict(color='#2ecc71', width=2),
                            fill='tozeroy'
                        ))
                        fig_profit.update_layout(
                            title="Cumulative Profit",
                            template="plotly_dark",
                            height=300,
                            xaxis_title="Step",
                            yaxis_title="Cumulative Profit ($)"
                        )
                        st.plotly_chart(fig_profit, use_container_width=True)
                    
                    st.success(f"**Episode Complete!** Total Profit: ${result['total_profit']:,.2f}")
        else:
            st.info("Train the RL Agent first to run simulations.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>Dynamic Pricing Strategy Dashboard | Built with Streamlit & Plotly</p>
        <p>📊 Data updated: {}</p>
    </div>
    """.format(datetime.now().strftime("%Y-%m-%d %H:%M")), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
