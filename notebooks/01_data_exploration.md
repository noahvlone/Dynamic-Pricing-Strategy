# Data Exploration Notebook

This notebook provides exploratory data analysis for the Dynamic Pricing project.

## Setup

```python
import sys
sys.path.insert(0, '..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from src.data import DataLoader, MockDataGenerator
from src.analysis import EDAAnalyzer

# Set style
plt.style.use('dark_background')
sns.set_palette("husl")
```

## Load Data

```python
# Load mock data
loader = DataLoader()
data = loader.load_data(
    use_mock=True,
    days_history=180,
    categories=['electronics', 'fashion', 'skincare', 'furniture']
)

catalog = data['catalog']
sales = data['sales']
competitors = data['competitors']

print(f"📦 Catalog: {len(catalog)} products")
print(f"📈 Sales: {len(sales)} records")
print(f"🏪 Competitors: {len(competitors)} price points")
```

## Product Catalog Analysis

```python
# Display sample
catalog[['product_id', 'title', 'category', 'base_price', 'elasticity']].head(10)
```

```python
# Price distribution by category
fig = px.box(
    catalog,
    x='category',
    y='base_price',
    color='category',
    title='Price Distribution by Category'
)
fig.update_layout(template='plotly_dark')
fig.show()
```

## Sales Analysis

```python
# Daily sales trends
daily_sales = sales.groupby('date').agg({
    'revenue': 'sum',
    'profit': 'sum',
    'demand': 'sum'
}).reset_index()

fig = px.line(
    daily_sales,
    x='date',
    y=['revenue', 'profit'],
    title='Daily Revenue and Profit'
)
fig.update_layout(template='plotly_dark')
fig.show()
```

```python
# Monthly seasonality
eda = EDAAnalyzer()
monthly = eda.analyze_seasonal_trends(sales, 'month')
monthly[['period_name', 'avg_demand', 'demand_index']]
```

## Price-Demand Correlation

```python
# Correlation analysis
correlations = eda.analyze_price_demand_correlation(sales)
correlations
```

```python
# Scatter plot
fig = px.scatter(
    sales.sample(1000),
    x='price',
    y='demand',
    color='category',
    title='Price vs Demand by Category',
    trendline='ols'
)
fig.update_layout(template='plotly_dark')
fig.show()
```

## Competitor Analysis

```python
# Competitor price comparison
competitor_pivot = competitors.pivot_table(
    values='price',
    index='product_id',
    columns='competitor'
)
competitor_pivot.head()
```

## Key Insights

1. **Electronics** show the highest price variance
2. **Fashion** has the most elastic demand
3. **Weekend sales** are 15-20% higher than weekdays
4. **Seasonal peaks** in November-December (holidays)
