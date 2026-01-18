# Elasticity Analysis Notebook

This notebook analyzes price elasticity of demand for different product categories.

## Setup

```python
import sys
sys.path.insert(0, '..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from src.data import DataLoader
from src.analysis import ElasticityAnalyzer

plt.style.use('dark_background')
```

## Load Data

```python
loader = DataLoader()
data = loader.load_data(use_mock=True, days_history=180)

catalog = data['catalog']
sales = data['sales']
```

## Price Elasticity by Category

```python
analyzer = ElasticityAnalyzer()
category_results = analyzer.analyze_by_category(sales, catalog)
category_results
```

## Elasticity Interpretation

| Elasticity | Type | Interpretation |
|------------|------|----------------|
| |E| > 2 | Highly Elastic | Small price changes have large demand impact |
| 1 < |E| < 2 | Elastic | Price sensitive customers |
| |E| = 1 | Unit Elastic | % price change = % demand change |
| |E| < 1 | Inelastic | Price insensitive, can increase prices |

## Demand Curves

```python
# Generate demand curves for each category
for category in ['electronics', 'fashion', 'skincare', 'furniture']:
    cat_data = catalog[catalog['category'] == category].iloc[0]
    
    curve = analyzer.generate_demand_curve(
        base_price=cat_data['base_price'],
        base_demand=cat_data['base_demand'],
        elasticity=cat_data['elasticity']
    )
    
    fig = px.line(
        curve,
        x='price',
        y=['demand', 'revenue'],
        title=f'{category.title()} Demand Curve'
    )
    fig.update_layout(template='plotly_dark')
    fig.show()
```

## Product-Level Elasticity

```python
product_results = analyzer.analyze_by_product(sales, top_n=20)
product_results[['product_id', 'category', 'elasticity', 'r_squared', 'significant']]
```

## Optimal Price Ranges

```python
# Calculate optimal price ranges based on elasticity
for _, row in category_results.iterrows():
    min_price, max_price = analyzer.get_optimal_price_range(
        elasticity=row['elasticity'],
        current_price=row['avg_price'],
        cost=row['avg_price'] * 0.4,  # Assuming 40% COGS
        margin_target=0.2
    )
    print(f"{row['category']}: ${min_price:.2f} - ${max_price:.2f}")
```

## Key Findings

1. **Fashion** has the highest elasticity (-2.2), requiring careful pricing
2. **Furniture** is most inelastic (-0.9), allowing price increases
3. **Skincare** shows moderate elasticity with brand loyalty effects
4. **Electronics** varies significantly by product type
