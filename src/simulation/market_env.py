"""
Market Simulator for Dynamic Pricing

Simulates market environment for testing pricing strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import json

from .buyer_model import BuyerBehaviorModel


@dataclass
class SimulationConfig:
    """Configuration for market simulation."""
    duration_days: int = 30
    initial_price: float = 100.0
    cost: float = 40.0
    base_demand: float = 100.0
    elasticity: float = -1.5
    initial_stock: int = 5000
    competitor_price: float = 100.0
    competitor_volatility: float = 0.02
    restock_threshold: int = 100
    restock_amount: int = 1000


class PricingStrategy:
    """Base class for pricing strategies."""
    
    def get_price(
        self,
        current_price: float,
        cost: float,
        stock: int,
        day: int,
        competitor_price: float,
        recent_sales: List[int]
    ) -> float:
        """Get price for current day."""
        raise NotImplementedError


class StaticPricingStrategy(PricingStrategy):
    """Always use the same fixed price."""
    
    def __init__(self, price: float):
        self.price = price
    
    def get_price(self, **kwargs) -> float:
        return self.price


class RulePricingStrategy(PricingStrategy):
    """Rule-based pricing strategy."""
    
    def __init__(
        self,
        base_price: float,
        min_margin: float = 0.2,
        competitor_match: bool = True,
        weekend_markup: float = 0.05,
        low_stock_markup: float = 0.1,
        low_stock_threshold: int = 200
    ):
        self.base_price = base_price
        self.min_margin = min_margin
        self.competitor_match = competitor_match
        self.weekend_markup = weekend_markup
        self.low_stock_markup = low_stock_markup
        self.low_stock_threshold = low_stock_threshold
    
    def get_price(
        self,
        current_price: float,
        cost: float,
        stock: int,
        day: int,
        competitor_price: float,
        recent_sales: List[int]
    ) -> float:
        price = self.base_price
        
        # Weekend markup
        if day % 7 >= 5:
            price *= (1 + self.weekend_markup)
        
        # Low stock markup
        if stock < self.low_stock_threshold:
            price *= (1 + self.low_stock_markup)
        
        # Competitor matching
        if self.competitor_match and competitor_price < price:
            price = max(competitor_price * 0.99, cost / (1 - self.min_margin))
        
        # Ensure minimum margin
        min_price = cost / (1 - self.min_margin)
        return max(price, min_price)


class MLPricingStrategy(PricingStrategy):
    """ML-based pricing using demand predictor and optimizer."""
    
    def __init__(
        self,
        optimizer_func: Callable[[float, float, float], float],
        base_price: float,
        min_price: float,
        max_price: float
    ):
        self.optimizer_func = optimizer_func
        self.base_price = base_price
        self.min_price = min_price
        self.max_price = max_price
    
    def get_price(
        self,
        current_price: float,
        cost: float,
        stock: int,
        day: int,
        competitor_price: float,
        recent_sales: List[int]
    ) -> float:
        try:
            optimal_price = self.optimizer_func(
                current_price, cost, competitor_price
            )
            return np.clip(optimal_price, self.min_price, self.max_price)
        except:
            return current_price


class RLPricingStrategy(PricingStrategy):
    """RL agent-based pricing strategy."""
    
    def __init__(
        self,
        rl_agent: Any,  # PricingRLAgent
        base_price: float,
        min_price: float,
        max_price: float,
        price_step_pct: float = 0.05
    ):
        self.rl_agent = rl_agent
        self.base_price = base_price
        self.min_price = min_price
        self.max_price = max_price
        self.price_step_pct = price_step_pct
    
    def _build_observation(
        self,
        current_price: float,
        stock: int,
        day: int,
        competitor_price: float,
        recent_sales: List[int],
        initial_stock: int
    ) -> np.ndarray:
        """Build observation vector for RL agent."""
        stock_norm = stock / initial_stock
        
        day_of_week = day % 7
        dow_onehot = np.zeros(7)
        dow_onehot[day_of_week] = 1
        
        price_ratio = current_price / self.base_price
        competitor_ratio = competitor_price / self.base_price
        
        base_demand = 100  # Default
        recent_demand = (
            np.mean(recent_sales[-5:]) / base_demand
            if recent_sales else 1.0
        )
        
        month = ((day // 30) % 12) + 1
        seasonal = 1.0  # Default
        
        obs = np.concatenate([
            [stock_norm],
            dow_onehot,
            [price_ratio, competitor_ratio, recent_demand, seasonal]
        ]).astype(np.float32)
        
        return obs
    
    def get_price(
        self,
        current_price: float,
        cost: float,
        stock: int,
        day: int,
        competitor_price: float,
        recent_sales: List[int],
        initial_stock: int = 5000
    ) -> float:
        # Build observation
        obs = self._build_observation(
            current_price, stock, day, competitor_price,
            recent_sales, initial_stock
        )
        
        # Get action from RL agent
        action, _ = self.rl_agent.predict_price_action(obs)
        
        # Convert action to price
        if hasattr(self.rl_agent, 'use_continuous_action') and \
           self.rl_agent.use_continuous_action:
            price_change_pct = float(action[0])
        else:
            if action == 0:
                price_change_pct = -self.price_step_pct
            elif action == 2:
                price_change_pct = self.price_step_pct
            else:
                price_change_pct = 0
        
        new_price = current_price * (1 + price_change_pct)
        return np.clip(new_price, self.min_price, self.max_price)


class MarketSimulator:
    """
    Simulates market dynamics for testing pricing strategies.
    
    Features:
    - Realistic demand simulation using buyer model
    - Competitor price simulation
    - Inventory management
    - Multiple pricing strategy comparison
    """
    
    def __init__(
        self,
        config: SimulationConfig = None,
        buyer_model: BuyerBehaviorModel = None,
        seed: int = 42
    ):
        """
        Initialize the market simulator.
        
        Args:
            config: Simulation configuration
            buyer_model: Buyer behavior model
            seed: Random seed
        """
        self.config = config or SimulationConfig()
        self.buyer_model = buyer_model or BuyerBehaviorModel(seed=seed)
        self.rng = np.random.RandomState(seed)
        
        # Demand function from buyer model
        self.demand_func = self.buyer_model.get_demand_function(
            base_price=self.config.initial_price,
            base_demand=self.config.base_demand,
            elasticity=self.config.elasticity
        )
    
    def _update_competitor_price(
        self,
        current_competitor_price: float
    ) -> float:
        """Simulate competitor price change."""
        change = self.rng.uniform(
            -self.config.competitor_volatility,
            self.config.competitor_volatility
        )
        new_price = current_competitor_price * (1 + change)
        
        # Keep competitor within reasonable range
        min_price = self.config.cost * 1.1
        max_price = self.config.initial_price * 1.5
        
        return np.clip(new_price, min_price, max_price)
    
    def run_simulation(
        self,
        strategy: PricingStrategy,
        strategy_name: str = "Custom"
    ) -> Dict:
        """
        Run a simulation with the given pricing strategy.
        
        Args:
            strategy: Pricing strategy to use
            strategy_name: Name for labeling results
            
        Returns:
            Dictionary with simulation results
        """
        # Initialize state
        stock = self.config.initial_stock
        current_price = self.config.initial_price
        competitor_price = self.config.competitor_price
        
        total_revenue = 0.0
        total_profit = 0.0
        total_sales = 0
        restock_cost = 0.0
        
        recent_sales: List[int] = []
        daily_records: List[Dict] = []
        
        for day in range(self.config.duration_days):
            is_weekend = day % 7 >= 5
            
            # Get price from strategy
            if isinstance(strategy, RLPricingStrategy):
                price = strategy.get_price(
                    current_price=current_price,
                    cost=self.config.cost,
                    stock=stock,
                    day=day,
                    competitor_price=competitor_price,
                    recent_sales=recent_sales,
                    initial_stock=self.config.initial_stock
                )
            else:
                price = strategy.get_price(
                    current_price=current_price,
                    cost=self.config.cost,
                    stock=stock,
                    day=day,
                    competitor_price=competitor_price,
                    recent_sales=recent_sales
                )
            
            # Calculate demand
            demand = self.demand_func(price, competitor_price, is_weekend)
            
            # Add randomness
            demand = max(0, int(demand + self.rng.normal(0, demand * 0.1)))
            
            # Actual sales limited by stock
            actual_sales = min(demand, stock)
            stock -= actual_sales
            
            # Calculate financials
            revenue = price * actual_sales
            profit = (price - self.config.cost) * actual_sales
            
            total_revenue += revenue
            total_profit += profit
            total_sales += actual_sales
            
            recent_sales.append(actual_sales)
            if len(recent_sales) > 30:
                recent_sales.pop(0)
            
            # Update competitor price
            competitor_price = self._update_competitor_price(competitor_price)
            
            # Restock if needed
            restocked = 0
            if stock < self.config.restock_threshold:
                restocked = self.config.restock_amount
                stock += restocked
                restock_cost += restocked * self.config.cost
            
            # Record daily data
            daily_records.append({
                "day": day + 1,
                "price": round(price, 2),
                "competitor_price": round(competitor_price, 2),
                "demand": demand,
                "sales": actual_sales,
                "stock": stock,
                "revenue": round(revenue, 2),
                "profit": round(profit, 2),
                "restocked": restocked,
                "is_weekend": is_weekend
            })
            
            current_price = price
        
        # Calculate summary metrics
        daily_df = pd.DataFrame(daily_records)
        
        return {
            "strategy": strategy_name,
            "summary": {
                "total_revenue": round(total_revenue, 2),
                "total_profit": round(total_profit, 2),
                "total_sales": total_sales,
                "avg_price": round(daily_df["price"].mean(), 2),
                "price_std": round(daily_df["price"].std(), 2),
                "avg_daily_profit": round(total_profit / self.config.duration_days, 2),
                "profit_margin": round(total_profit / total_revenue * 100, 2)
                    if total_revenue > 0 else 0,
                "fill_rate": round(daily_df["sales"].sum() / daily_df["demand"].sum() * 100, 2)
                    if daily_df["demand"].sum() > 0 else 0,
                "restock_cost": round(restock_cost, 2)
            },
            "daily_data": daily_df,
            "config": {
                "duration_days": self.config.duration_days,
                "initial_price": self.config.initial_price,
                "cost": self.config.cost,
                "base_demand": self.config.base_demand,
                "elasticity": self.config.elasticity
            }
        }
    
    def compare_strategies(
        self,
        strategies: Dict[str, PricingStrategy]
    ) -> pd.DataFrame:
        """
        Compare multiple pricing strategies.
        
        Args:
            strategies: Dictionary mapping strategy name to PricingStrategy
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for name, strategy in strategies.items():
            print(f"🔄 Running simulation: {name}...")
            result = self.run_simulation(strategy, name)
            
            row = {"strategy": name}
            row.update(result["summary"])
            results.append(row)
        
        comparison_df = pd.DataFrame(results)
        
        # Add relative performance
        baseline_profit = comparison_df.loc[
            comparison_df["strategy"] == "Static", "total_profit"
        ].values
        
        if len(baseline_profit) > 0:
            comparison_df["vs_static_pct"] = (
                (comparison_df["total_profit"] - baseline_profit[0]) /
                baseline_profit[0] * 100
            ).round(2)
        
        return comparison_df
    
    def run_ab_test(
        self,
        strategy_a: PricingStrategy,
        strategy_b: PricingStrategy,
        name_a: str = "Strategy A",
        name_b: str = "Strategy B",
        num_trials: int = 10
    ) -> Dict:
        """
        Run A/B test between two strategies.
        
        Args:
            strategy_a: First strategy
            strategy_b: Second strategy
            name_a: Name for first strategy
            name_b: Name for second strategy
            num_trials: Number of simulation trials
            
        Returns:
            Dictionary with A/B test results
        """
        profits_a = []
        profits_b = []
        
        print(f"🧪 Running A/B test ({num_trials} trials)...")
        
        for trial in range(num_trials):
            # Reset random state for fair comparison
            self.rng = np.random.RandomState(42 + trial)
            self.buyer_model.rng = np.random.RandomState(42 + trial)
            
            result_a = self.run_simulation(strategy_a, name_a)
            profits_a.append(result_a["summary"]["total_profit"])
            
            # Reset again for same conditions
            self.rng = np.random.RandomState(42 + trial)
            self.buyer_model.rng = np.random.RandomState(42 + trial)
            
            result_b = self.run_simulation(strategy_b, name_b)
            profits_b.append(result_b["summary"]["total_profit"])
        
        # Statistical test
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(profits_a, profits_b)
        
        mean_a = np.mean(profits_a)
        mean_b = np.mean(profits_b)
        
        winner = name_a if mean_a > mean_b else name_b
        improvement = abs(mean_a - mean_b) / min(mean_a, mean_b) * 100
        
        print(f"\n📊 A/B Test Results:")
        print(f"   {name_a}: ${mean_a:,.2f} ± ${np.std(profits_a):,.2f}")
        print(f"   {name_b}: ${mean_b:,.2f} ± ${np.std(profits_b):,.2f}")
        print(f"   Winner: {winner} (+{improvement:.1f}%)")
        print(f"   P-value: {p_value:.4f}")
        print(f"   Statistically Significant: {p_value < 0.05}")
        
        return {
            "strategy_a": {
                "name": name_a,
                "mean_profit": round(mean_a, 2),
                "std_profit": round(np.std(profits_a), 2),
                "profits": profits_a
            },
            "strategy_b": {
                "name": name_b,
                "mean_profit": round(mean_b, 2),
                "std_profit": round(np.std(profits_b), 2),
                "profits": profits_b
            },
            "t_statistic": round(t_stat, 4),
            "p_value": round(p_value, 6),
            "significant": p_value < 0.05,
            "winner": winner,
            "improvement_pct": round(improvement, 2)
        }


if __name__ == "__main__":
    # Example usage
    print("🚀 Market Simulation Demo\n")
    
    # Create simulator
    config = SimulationConfig(
        duration_days=30,
        initial_price=100.0,
        cost=40.0,
        base_demand=100.0,
        elasticity=-1.5
    )
    
    simulator = MarketSimulator(config)
    
    # Define strategies
    strategies = {
        "Static": StaticPricingStrategy(price=100.0),
        "Rule-Based": RulePricingStrategy(
            base_price=100.0,
            min_margin=0.25,
            competitor_match=True
        )
    }
    
    # Compare strategies
    comparison = simulator.compare_strategies(strategies)
    print("\n📊 Strategy Comparison:")
    print(comparison[["strategy", "total_revenue", "total_profit", "avg_price"]])
    
    # Run A/B test
    ab_result = simulator.run_ab_test(
        strategies["Static"],
        strategies["Rule-Based"],
        "Static",
        "Rule-Based",
        num_trials=5
    )
