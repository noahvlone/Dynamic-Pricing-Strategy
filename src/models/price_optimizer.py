"""
Price Optimizer using SciPy

Finds optimal prices to maximize profit using demand predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from scipy.optimize import minimize, minimize_scalar, differential_evolution
from dataclasses import dataclass


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    optimal_price: float
    expected_demand: float
    expected_revenue: float
    expected_profit: float
    profit_increase_pct: float
    current_price: float
    current_profit: float
    optimization_success: bool
    message: str


class PriceOptimizer:
    """
    Price optimizer using mathematical optimization.
    
    Objective: Maximize Profit = (Price - Cost) × Predicted_Demand(Price)
    
    The demand function is either:
    - Provided by a trained ML model
    - Estimated using price elasticity
    """
    
    def __init__(
        self,
        demand_predictor: Optional[Callable] = None,
        default_elasticity: float = -1.5
    ):
        """
        Initialize the price optimizer.
        
        Args:
            demand_predictor: Optional callable that predicts demand given price
            default_elasticity: Default price elasticity for analytical optimization
        """
        self.demand_predictor = demand_predictor
        self.default_elasticity = default_elasticity
    
    def _elasticity_demand_function(
        self,
        price: float,
        base_price: float,
        base_demand: float,
        elasticity: float
    ) -> float:
        """
        Calculate demand using elasticity formula.
        
        Q = Q0 * (P / P0) ^ E
        """
        if price <= 0 or base_price <= 0:
            return 0
        return base_demand * np.power(price / base_price, elasticity)
    
    def _profit_function(
        self,
        price: float,
        cost: float,
        demand_func: Callable[[float], float]
    ) -> float:
        """
        Calculate profit at a given price.
        
        Profit = (Price - Cost) × Demand(Price)
        """
        if price <= cost:
            return 0
        demand = demand_func(price)
        return (price - cost) * demand
    
    def optimize_price_analytical(
        self,
        base_price: float,
        base_demand: float,
        cost: float,
        elasticity: float = None,
        price_bounds: Tuple[float, float] = None
    ) -> OptimizationResult:
        """
        Optimize price using analytical demand function (elasticity-based).
        
        For constant elasticity demand: Q = Q0 * (P/P0)^E
        Optimal price = Cost * E / (E + 1)  (for E < -1)
        
        Args:
            base_price: Reference price
            base_demand: Reference demand at base price
            cost: Cost of goods sold
            elasticity: Price elasticity (should be negative)
            price_bounds: Optional (min_price, max_price) tuple
            
        Returns:
            OptimizationResult with optimal price and metrics
        """
        elasticity = elasticity or self.default_elasticity
        
        # Set default bounds
        if price_bounds is None:
            price_bounds = (cost * 1.1, base_price * 2.5)
        
        # Define demand function
        def demand_func(p):
            return self._elasticity_demand_function(
                p, base_price, base_demand, elasticity
            )
        
        # Define negative profit (for minimization)
        def neg_profit(p):
            return -self._profit_function(p, cost, demand_func)
        
        # Optimize using bounded minimization
        result = minimize_scalar(
            neg_profit,
            bounds=price_bounds,
            method="bounded"
        )
        
        optimal_price = result.x
        optimal_demand = demand_func(optimal_price)
        optimal_revenue = optimal_price * optimal_demand
        optimal_profit = -result.fun
        
        # Calculate current profit for comparison
        current_demand = demand_func(base_price)
        current_profit = (base_price - cost) * current_demand
        
        profit_increase = (
            (optimal_profit - current_profit) / current_profit * 100
            if current_profit > 0 else 0
        )
        
        return OptimizationResult(
            optimal_price=round(optimal_price, 2),
            expected_demand=round(optimal_demand, 0),
            expected_revenue=round(optimal_revenue, 2),
            expected_profit=round(optimal_profit, 2),
            profit_increase_pct=round(profit_increase, 2),
            current_price=base_price,
            current_profit=round(current_profit, 2),
            optimization_success=result.success,
            message="Analytical optimization using elasticity"
        )
    
    def optimize_price_with_predictor(
        self,
        product_id: str,
        current_data: pd.DataFrame,
        catalog: pd.DataFrame,
        cost: float,
        price_bounds: Tuple[float, float] = None
    ) -> OptimizationResult:
        """
        Optimize price using ML demand predictor.
        
        Args:
            product_id: Product to optimize
            current_data: Current sales data
            catalog: Product catalog
            cost: Cost of goods sold
            price_bounds: Optional (min_price, max_price) tuple
            
        Returns:
            OptimizationResult with optimal price and metrics
        """
        if self.demand_predictor is None:
            raise ValueError("No demand predictor set. Use set_demand_predictor().")
        
        # Get current price
        product_info = catalog[catalog["product_id"] == product_id].iloc[0]
        current_price = product_info.get("current_price", product_info["base_price"])
        
        # Set default bounds
        if price_bounds is None:
            price_bounds = (cost * 1.1, current_price * 2.0)
        
        # Define demand function using predictor
        def demand_func(price):
            prices = np.array([price])
            return self.demand_predictor(
                product_id, prices, current_data, catalog
            )[0]
        
        # Define negative profit (for minimization)
        def neg_profit(p):
            return -self._profit_function(p[0], cost, demand_func)
        
        # Optimize using L-BFGS-B
        result = minimize(
            neg_profit,
            x0=[current_price],
            bounds=[price_bounds],
            method="L-BFGS-B"
        )
        
        optimal_price = result.x[0]
        optimal_demand = demand_func(optimal_price)
        optimal_revenue = optimal_price * optimal_demand
        optimal_profit = -result.fun
        
        # Calculate current profit
        current_demand = demand_func(current_price)
        current_profit = (current_price - cost) * current_demand
        
        profit_increase = (
            (optimal_profit - current_profit) / current_profit * 100
            if current_profit > 0 else 0
        )
        
        return OptimizationResult(
            optimal_price=round(optimal_price, 2),
            expected_demand=round(optimal_demand, 0),
            expected_revenue=round(optimal_revenue, 2),
            expected_profit=round(optimal_profit, 2),
            profit_increase_pct=round(profit_increase, 2),
            current_price=current_price,
            current_profit=round(current_profit, 2),
            optimization_success=result.success,
            message="ML-based optimization using demand predictor"
        )
    
    def set_demand_predictor(self, predictor: Callable) -> None:
        """
        Set the demand predictor function.
        
        Args:
            predictor: Callable that takes (product_id, prices, data, catalog)
                      and returns predicted demands
        """
        self.demand_predictor = predictor
    
    def optimize_multi_product(
        self,
        products: pd.DataFrame,
        use_analytical: bool = True,
        **kwargs
    ) -> pd.DataFrame:
        """
        Optimize prices for multiple products.
        
        Args:
            products: DataFrame with product_id, base_price, base_demand, cost, elasticity
            use_analytical: Use analytical optimization (vs ML predictor)
            **kwargs: Additional arguments for optimization
            
        Returns:
            DataFrame with optimization results
        """
        results = []
        
        for _, product in products.iterrows():
            try:
                if use_analytical:
                    result = self.optimize_price_analytical(
                        base_price=product["base_price"],
                        base_demand=product.get("base_demand", 100),
                        cost=product["cost"],
                        elasticity=product.get("elasticity", self.default_elasticity),
                        **kwargs
                    )
                else:
                    result = self.optimize_price_with_predictor(
                        product_id=product["product_id"],
                        cost=product["cost"],
                        **kwargs
                    )
                
                results.append({
                    "product_id": product["product_id"],
                    "category": product.get("category", "Unknown"),
                    "current_price": result.current_price,
                    "optimal_price": result.optimal_price,
                    "price_change_pct": round(
                        (result.optimal_price - result.current_price) /
                        result.current_price * 100, 2
                    ),
                    "expected_demand": result.expected_demand,
                    "expected_profit": result.expected_profit,
                    "profit_increase_pct": result.profit_increase_pct,
                    "success": result.optimization_success
                })
            
            except Exception as e:
                results.append({
                    "product_id": product["product_id"],
                    "category": product.get("category", "Unknown"),
                    "error": str(e)
                })
        
        return pd.DataFrame(results)
    
    def generate_profit_curve(
        self,
        base_price: float,
        base_demand: float,
        cost: float,
        elasticity: float = None,
        num_points: int = 100
    ) -> pd.DataFrame:
        """
        Generate profit curve across price range.
        
        Args:
            base_price: Reference price
            base_demand: Reference demand
            cost: Cost of goods sold
            elasticity: Price elasticity
            num_points: Number of points on curve
            
        Returns:
            DataFrame with price, demand, revenue, profit
        """
        elasticity = elasticity or self.default_elasticity
        
        prices = np.linspace(cost * 1.1, base_price * 2.5, num_points)
        
        data = []
        for price in prices:
            demand = self._elasticity_demand_function(
                price, base_price, base_demand, elasticity
            )
            revenue = price * demand
            profit = (price - cost) * demand
            
            data.append({
                "price": round(price, 2),
                "demand": round(demand, 0),
                "revenue": round(revenue, 2),
                "profit": round(profit, 2),
                "margin_pct": round((price - cost) / price * 100, 2)
            })
        
        return pd.DataFrame(data)
    
    def sensitivity_analysis(
        self,
        base_price: float,
        base_demand: float,
        cost: float,
        elasticity_range: Tuple[float, float] = (-3.0, -0.5),
        num_points: int = 20
    ) -> pd.DataFrame:
        """
        Perform sensitivity analysis on elasticity.
        
        Args:
            base_price: Reference price
            base_demand: Reference demand
            cost: Cost of goods sold
            elasticity_range: Range of elasticities to test
            num_points: Number of elasticity values
            
        Returns:
            DataFrame with sensitivity results
        """
        elasticities = np.linspace(
            elasticity_range[0], elasticity_range[1], num_points
        )
        
        results = []
        for elasticity in elasticities:
            result = self.optimize_price_analytical(
                base_price=base_price,
                base_demand=base_demand,
                cost=cost,
                elasticity=elasticity
            )
            
            results.append({
                "elasticity": round(elasticity, 2),
                "optimal_price": result.optimal_price,
                "price_change_pct": round(
                    (result.optimal_price - base_price) / base_price * 100, 2
                ),
                "expected_profit": result.expected_profit,
                "profit_increase_pct": result.profit_increase_pct
            })
        
        return pd.DataFrame(results)


if __name__ == "__main__":
    # Example usage
    optimizer = PriceOptimizer()
    
    # Single product optimization
    result = optimizer.optimize_price_analytical(
        base_price=100,
        base_demand=500,
        cost=40,
        elasticity=-1.8
    )
    
    print("🎯 Optimization Result:")
    print(f"   Current Price: ${result.current_price}")
    print(f"   Optimal Price: ${result.optimal_price}")
    print(f"   Expected Demand: {result.expected_demand}")
    print(f"   Expected Profit: ${result.expected_profit}")
    print(f"   Profit Increase: {result.profit_increase_pct}%")
    
    # Generate profit curve
    print("\n📈 Profit Curve:")
    curve = optimizer.generate_profit_curve(
        base_price=100,
        base_demand=500,
        cost=40,
        elasticity=-1.8
    )
    print(curve[["price", "demand", "profit"]].head(10))
    
    # Sensitivity analysis
    print("\n🔬 Sensitivity Analysis:")
    sensitivity = optimizer.sensitivity_analysis(
        base_price=100,
        base_demand=500,
        cost=40
    )
    print(sensitivity)
