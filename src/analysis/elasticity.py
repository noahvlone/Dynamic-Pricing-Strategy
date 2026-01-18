"""
Price Elasticity Analyzer

Calculates and analyzes price elasticity of demand for products.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
from sklearn.linear_model import LinearRegression
import warnings


class ElasticityAnalyzer:
    """
    Analyzes price elasticity of demand.
    
    Price Elasticity Formula:
    E_p = (% Change in Quantity Demanded) / (% Change in Price)
    
    Interpretation:
    - |E_p| > 1: Elastic (demand sensitive to price)
    - |E_p| < 1: Inelastic (demand insensitive to price)
    - |E_p| = 1: Unit elastic
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize the elasticity analyzer.
        
        Args:
            significance_level: Statistical significance threshold
        """
        self.significance_level = significance_level
        self.results_cache: Dict[str, Dict] = {}
    
    def calculate_point_elasticity(
        self,
        price: float,
        quantity: float,
        price_change: float,
        quantity_change: float
    ) -> float:
        """
        Calculate point elasticity at a specific price-quantity pair.
        
        Args:
            price: Current price
            quantity: Current quantity demanded
            price_change: Change in price (delta P)
            quantity_change: Change in quantity (delta Q)
            
        Returns:
            Point elasticity value
        """
        if price_change == 0 or price == 0:
            return 0.0
        
        pct_quantity_change = quantity_change / quantity if quantity != 0 else 0
        pct_price_change = price_change / price
        
        return pct_quantity_change / pct_price_change
    
    def calculate_arc_elasticity(
        self,
        price1: float,
        price2: float,
        quantity1: float,
        quantity2: float
    ) -> float:
        """
        Calculate arc elasticity between two price-quantity pairs.
        Uses midpoint method for better accuracy.
        
        Args:
            price1: Initial price
            price2: Final price
            quantity1: Initial quantity
            quantity2: Final quantity
            
        Returns:
            Arc elasticity value
        """
        avg_price = (price1 + price2) / 2
        avg_quantity = (quantity1 + quantity2) / 2
        
        if avg_price == 0 or avg_quantity == 0:
            return 0.0
        
        pct_quantity_change = (quantity2 - quantity1) / avg_quantity
        pct_price_change = (price2 - price1) / avg_price
        
        if pct_price_change == 0:
            return 0.0
        
        return pct_quantity_change / pct_price_change
    
    def estimate_elasticity_regression(
        self,
        sales_data: pd.DataFrame,
        product_id: Optional[str] = None,
        price_col: str = "price",
        demand_col: str = "demand"
    ) -> Dict:
        """
        Estimate price elasticity using log-log linear regression.
        
        ln(Q) = a + E_p * ln(P) + error
        
        Where E_p is the elasticity coefficient.
        
        Args:
            sales_data: DataFrame with price and demand data
            product_id: Optional product ID to filter
            price_col: Column name for price
            demand_col: Column name for demand/quantity
            
        Returns:
            Dictionary with elasticity estimate and statistics
        """
        df = sales_data.copy()
        
        # Filter by product if specified
        if product_id and "product_id" in df.columns:
            df = df[df["product_id"] == product_id]
        
        # Remove zero/negative values for log transformation
        df = df[(df[price_col] > 0) & (df[demand_col] > 0)]
        
        if len(df) < 10:
            return {
                "elasticity": None,
                "error": "Insufficient data points (need at least 10)"
            }
        
        # Log transformation
        log_price = np.log(df[price_col].values).reshape(-1, 1)
        log_demand = np.log(df[demand_col].values)
        
        # Fit linear regression
        model = LinearRegression()
        model.fit(log_price, log_demand)
        
        elasticity = model.coef_[0]
        
        # Calculate R-squared
        y_pred = model.predict(log_price)
        ss_res = np.sum((log_demand - y_pred) ** 2)
        ss_tot = np.sum((log_demand - np.mean(log_demand)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Calculate standard error and p-value
        n = len(df)
        mse = ss_res / (n - 2) if n > 2 else 0
        se_coef = np.sqrt(mse / np.sum((log_price - np.mean(log_price)) ** 2))
        
        t_stat = elasticity / se_coef if se_coef != 0 else 0
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))
        
        # Determine elasticity type
        if abs(elasticity) > 1:
            elasticity_type = "Elastic"
        elif abs(elasticity) < 1:
            elasticity_type = "Inelastic"
        else:
            elasticity_type = "Unit Elastic"
        
        result = {
            "elasticity": round(elasticity, 4),
            "elasticity_type": elasticity_type,
            "r_squared": round(r_squared, 4),
            "std_error": round(se_coef, 4),
            "t_statistic": round(t_stat, 4),
            "p_value": round(p_value, 6),
            "significant": p_value < self.significance_level,
            "n_observations": n,
            "intercept": round(model.intercept_, 4)
        }
        
        # Cache result
        if product_id:
            self.results_cache[product_id] = result
        
        return result
    
    def analyze_by_category(
        self,
        sales_data: pd.DataFrame,
        catalog: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze elasticity by product category.
        
        Args:
            sales_data: Sales DataFrame
            catalog: Product catalog DataFrame
            
        Returns:
            DataFrame with elasticity by category
        """
        results = []
        
        for category in sales_data["category"].unique():
            category_sales = sales_data[sales_data["category"] == category]
            
            result = self.estimate_elasticity_regression(category_sales)
            result["category"] = category
            
            # Add category stats
            result["avg_price"] = round(category_sales["price"].mean(), 2)
            result["avg_demand"] = round(category_sales["demand"].mean(), 2)
            result["total_revenue"] = round(category_sales["revenue"].sum(), 2)
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def analyze_by_product(
        self,
        sales_data: pd.DataFrame,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Analyze elasticity for individual products.
        
        Args:
            sales_data: Sales DataFrame
            top_n: Number of top products to analyze
            
        Returns:
            DataFrame with elasticity by product
        """
        # Get products with most data
        product_counts = sales_data["product_id"].value_counts()
        top_products = product_counts.head(top_n).index.tolist()
        
        results = []
        for product_id in top_products:
            result = self.estimate_elasticity_regression(
                sales_data, product_id=product_id
            )
            
            if result.get("elasticity") is not None:
                result["product_id"] = product_id
                
                # Get product info
                product_sales = sales_data[
                    sales_data["product_id"] == product_id
                ]
                result["category"] = product_sales["category"].iloc[0]
                result["avg_price"] = round(product_sales["price"].mean(), 2)
                result["avg_demand"] = round(product_sales["demand"].mean(), 2)
                
                results.append(result)
        
        return pd.DataFrame(results)
    
    def get_optimal_price_range(
        self,
        elasticity: float,
        current_price: float,
        cost: float,
        margin_target: float = 0.2
    ) -> Tuple[float, float]:
        """
        Calculate optimal price range based on elasticity.
        
        Args:
            elasticity: Price elasticity coefficient
            current_price: Current product price
            cost: Product cost (COGS)
            margin_target: Minimum margin target
            
        Returns:
            Tuple of (min_price, max_price)
        """
        # Minimum price based on cost and margin target
        min_price = cost / (1 - margin_target) if margin_target < 1 else cost
        
        # Adjust range based on elasticity
        if abs(elasticity) > 2:
            # Very elastic: narrow range, focus on lower prices
            range_mult = 0.15
        elif abs(elasticity) > 1:
            # Elastic: moderate range
            range_mult = 0.25
        else:
            # Inelastic: wider range, can push higher
            range_mult = 0.35
        
        max_price = current_price * (1 + range_mult)
        min_price = max(min_price, current_price * (1 - range_mult))
        
        return (round(min_price, 2), round(max_price, 2))
    
    def generate_demand_curve(
        self,
        base_price: float,
        base_demand: float,
        elasticity: float,
        price_range: Tuple[float, float] = None,
        num_points: int = 50
    ) -> pd.DataFrame:
        """
        Generate a demand curve based on elasticity.
        
        Q = Q0 * (P / P0) ^ E
        
        Args:
            base_price: Reference price point
            base_demand: Reference demand at base price
            elasticity: Price elasticity
            price_range: Tuple of (min_price, max_price)
            num_points: Number of points on the curve
            
        Returns:
            DataFrame with price and predicted demand
        """
        if price_range is None:
            price_range = (base_price * 0.5, base_price * 1.5)
        
        prices = np.linspace(price_range[0], price_range[1], num_points)
        
        # Q = Q0 * (P / P0) ^ E
        demands = base_demand * np.power(prices / base_price, elasticity)
        revenues = prices * demands
        
        return pd.DataFrame({
            "price": prices,
            "demand": demands,
            "revenue": revenues,
            "price_pct_change": (prices - base_price) / base_price * 100
        })


if __name__ == "__main__":
    # Example usage
    from src.data import MockDataGenerator
    
    # Generate mock data
    generator = MockDataGenerator()
    data = generator.generate_complete_dataset(days_history=90)
    
    # Analyze elasticity
    analyzer = ElasticityAnalyzer()
    
    # By category
    print("📊 Elasticity by Category:")
    category_results = analyzer.analyze_by_category(
        data["sales"], data["catalog"]
    )
    print(category_results[["category", "elasticity", "r_squared", "significant"]])
    
    # Generate demand curve
    print("\n📈 Demand Curve Example:")
    curve = analyzer.generate_demand_curve(
        base_price=100,
        base_demand=500,
        elasticity=-1.5
    )
    print(curve.head(10))
