"""
Buyer Behavior Model

Simulates realistic buyer behavior based on price sensitivity and market conditions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats


@dataclass
class BuyerSegment:
    """Defines a buyer segment with specific characteristics."""
    name: str
    proportion: float  # Fraction of total buyers
    price_sensitivity: float  # Elasticity multiplier
    brand_loyalty: float  # 0-1, higher = more loyal
    impulse_factor: float  # Random purchase probability
    preferred_discount_threshold: float  # Discount % to trigger purchase


class BuyerBehaviorModel:
    """
    Models realistic buyer behavior for market simulation.
    
    Features:
    - Multiple buyer segments with different characteristics
    - Price sensitivity based on elasticity
    - Brand loyalty effects
    - Impulse buying behavior
    - Competitor price comparison
    - Time-of-day and day-of-week effects
    """
    
    # Default buyer segments
    DEFAULT_SEGMENTS = [
        BuyerSegment(
            name="Price Sensitive",
            proportion=0.35,
            price_sensitivity=1.5,  # More elastic
            brand_loyalty=0.2,
            impulse_factor=0.1,
            preferred_discount_threshold=15
        ),
        BuyerSegment(
            name="Value Seeker",
            proportion=0.30,
            price_sensitivity=1.0,  # Normal elasticity
            brand_loyalty=0.5,
            impulse_factor=0.2,
            preferred_discount_threshold=10
        ),
        BuyerSegment(
            name="Quality Focused",
            proportion=0.20,
            price_sensitivity=0.6,  # Less elastic
            brand_loyalty=0.7,
            impulse_factor=0.3,
            preferred_discount_threshold=5
        ),
        BuyerSegment(
            name="Premium Buyer",
            proportion=0.15,
            price_sensitivity=0.3,  # Inelastic
            brand_loyalty=0.9,
            impulse_factor=0.4,
            preferred_discount_threshold=0
        )
    ]
    
    def __init__(
        self,
        segments: List[BuyerSegment] = None,
        base_conversion_rate: float = 0.03,
        seed: int = 42
    ):
        """
        Initialize the buyer behavior model.
        
        Args:
            segments: List of buyer segments
            base_conversion_rate: Base probability of purchase
            seed: Random seed
        """
        self.segments = segments or self.DEFAULT_SEGMENTS
        self.base_conversion_rate = base_conversion_rate
        self.rng = np.random.RandomState(seed)
        
        # Validate segment proportions
        total_prop = sum(s.proportion for s in self.segments)
        if abs(total_prop - 1.0) > 0.01:
            # Normalize proportions
            for segment in self.segments:
                segment.proportion /= total_prop
    
    def _get_segment_probabilities(self) -> np.ndarray:
        """Get segment selection probabilities."""
        return np.array([s.proportion for s in self.segments])
    
    def sample_buyers(
        self,
        num_potential_buyers: int
    ) -> List[Dict]:
        """
        Sample potential buyers with their characteristics.
        
        Args:
            num_potential_buyers: Number of potential buyers to sample
            
        Returns:
            List of buyer characteristic dictionaries
        """
        segment_probs = self._get_segment_probabilities()
        segment_indices = self.rng.choice(
            len(self.segments),
            size=num_potential_buyers,
            p=segment_probs
        )
        
        buyers = []
        for idx in segment_indices:
            segment = self.segments[idx]
            buyers.append({
                "segment": segment.name,
                "price_sensitivity": segment.price_sensitivity,
                "brand_loyalty": segment.brand_loyalty,
                "impulse_factor": segment.impulse_factor,
                "discount_threshold": segment.preferred_discount_threshold
            })
        
        return buyers
    
    def calculate_purchase_probability(
        self,
        price: float,
        base_price: float,
        competitor_price: float,
        segment: BuyerSegment,
        is_weekend: bool = False,
        has_promotion: bool = False
    ) -> float:
        """
        Calculate probability of purchase for a buyer.
        
        Args:
            price: Current price
            base_price: Reference/regular price
            competitor_price: Competitor's price
            segment: Buyer's segment
            is_weekend: Whether it's weekend
            has_promotion: Whether there's an active promotion
            
        Returns:
            Purchase probability (0-1)
        """
        # Start with base conversion rate
        prob = self.base_conversion_rate
        
        # Price effect (discount from base price)
        discount_pct = (base_price - price) / base_price * 100
        
        if discount_pct > segment.preferred_discount_threshold:
            # Discount exceeds threshold, boost probability
            excess_discount = discount_pct - segment.preferred_discount_threshold
            prob *= (1 + excess_discount * 0.02)
        elif discount_pct < -5:
            # Price higher than base, reduce probability
            prob *= (1 - abs(discount_pct) * 0.03 * segment.price_sensitivity)
        
        # Competitor price effect
        price_vs_competitor = (price - competitor_price) / competitor_price
        
        if price_vs_competitor > 0.1:
            # We're more expensive, some buyers switch
            switch_rate = price_vs_competitor * (1 - segment.brand_loyalty)
            prob *= (1 - switch_rate)
        elif price_vs_competitor < -0.1:
            # We're cheaper, attract some competitor customers
            attract_rate = abs(price_vs_competitor) * 0.2
            prob *= (1 + attract_rate)
        
        # Impulse buying factor
        impulse_bonus = self.rng.random() * segment.impulse_factor
        prob += impulse_bonus * 0.01
        
        # Weekend effect
        if is_weekend:
            prob *= 1.15
        
        # Promotion effect
        if has_promotion:
            prob *= 1.3
        
        # Ensure valid probability
        return np.clip(prob, 0, 1)
    
    def simulate_demand(
        self,
        price: float,
        base_price: float,
        competitor_price: float,
        potential_buyers: int,
        is_weekend: bool = False,
        has_promotion: bool = False
    ) -> Dict:
        """
        Simulate demand given market conditions.
        
        Args:
            price: Current price
            base_price: Reference price
            competitor_price: Competitor's price
            potential_buyers: Number of potential buyers
            is_weekend: Whether it's weekend
            has_promotion: Whether there's a promotion
            
        Returns:
            Dictionary with demand metrics by segment
        """
        buyers = self.sample_buyers(potential_buyers)
        
        segment_metrics = {}
        total_purchases = 0
        
        for segment in self.segments:
            segment_buyers = [b for b in buyers if b["segment"] == segment.name]
            
            purchases = 0
            for _ in segment_buyers:
                prob = self.calculate_purchase_probability(
                    price=price,
                    base_price=base_price,
                    competitor_price=competitor_price,
                    segment=segment,
                    is_weekend=is_weekend,
                    has_promotion=has_promotion
                )
                
                if self.rng.random() < prob:
                    purchases += 1
            
            segment_metrics[segment.name] = {
                "potential_buyers": len(segment_buyers),
                "purchases": purchases,
                "conversion_rate": purchases / len(segment_buyers)
                    if segment_buyers else 0
            }
            total_purchases += purchases
        
        return {
            "total_demand": total_purchases,
            "total_potential": potential_buyers,
            "overall_conversion": total_purchases / potential_buyers
                if potential_buyers > 0 else 0,
            "segment_breakdown": segment_metrics
        }
    
    def get_demand_function(
        self,
        base_price: float,
        base_demand: float,
        elasticity: float
    ):
        """
        Create a demand function for use in simulations.
        
        Args:
            base_price: Reference price
            base_demand: Reference demand
            elasticity: Price elasticity
            
        Returns:
            Callable demand function
        """
        def demand_func(
            price: float,
            competitor_price: float = None,
            is_weekend: bool = False
        ) -> float:
            competitor_price = competitor_price or base_price
            
            # Base demand from elasticity
            price_ratio = price / base_price
            demand = base_demand * np.power(price_ratio, elasticity)
            
            # Apply segment-weighted adjustments
            for segment in self.segments:
                segment_effect = 1.0
                
                # Price sensitivity adjustment
                if price > base_price:
                    segment_effect *= (1 - (price - base_price) / base_price
                                      * segment.price_sensitivity * 0.5)
                
                # Competitor effect
                if competitor_price and price > competitor_price:
                    competitive_pressure = (price - competitor_price) / competitor_price
                    segment_effect *= (1 - competitive_pressure
                                      * (1 - segment.brand_loyalty) * 0.3)
                
                demand *= (1 + (segment_effect - 1) * segment.proportion)
            
            # Weekend boost
            if is_weekend:
                demand *= 1.1
            
            # Add noise
            demand *= self.rng.normal(1.0, 0.05)
            
            return max(0, demand)
        
        return demand_func
    
    def generate_synthetic_sales(
        self,
        num_days: int = 30,
        base_price: float = 100.0,
        base_demand: float = 100.0,
        elasticity: float = -1.5,
        price_strategy: str = "dynamic"
    ) -> pd.DataFrame:
        """
        Generate synthetic sales data using buyer model.
        
        Args:
            num_days: Number of days to simulate
            base_price: Reference price
            base_demand: Reference demand
            elasticity: Price elasticity
            price_strategy: "static", "random", or "dynamic"
            
        Returns:
            DataFrame with sales data
        """
        demand_func = self.get_demand_function(base_price, base_demand, elasticity)
        
        records = []
        current_price = base_price
        competitor_price = base_price
        
        for day in range(num_days):
            is_weekend = day % 7 >= 5
            
            # Update price based on strategy
            if price_strategy == "static":
                price = base_price
            elif price_strategy == "random":
                price = base_price * (1 + self.rng.uniform(-0.15, 0.15))
            else:  # dynamic
                # Simple dynamic: lower price on weekdays, higher on weekends
                if is_weekend:
                    price = current_price * 1.05
                else:
                    price = current_price * 0.98
                price = np.clip(price, base_price * 0.7, base_price * 1.3)
                current_price = price
            
            # Update competitor price
            competitor_price *= (1 + self.rng.uniform(-0.02, 0.02))
            
            # Calculate demand
            demand = demand_func(price, competitor_price, is_weekend)
            
            records.append({
                "day": day + 1,
                "price": round(price, 2),
                "competitor_price": round(competitor_price, 2),
                "demand": max(0, int(round(demand))),
                "revenue": round(price * demand, 2),
                "is_weekend": is_weekend,
                "strategy": price_strategy
            })
        
        return pd.DataFrame(records)


if __name__ == "__main__":
    # Example usage
    model = BuyerBehaviorModel()
    
    # Simulate demand
    print("📊 Demand Simulation:")
    result = model.simulate_demand(
        price=95,
        base_price=100,
        competitor_price=100,
        potential_buyers=1000,
        is_weekend=True
    )
    print(f"   Total Demand: {result['total_demand']}")
    print(f"   Conversion Rate: {result['overall_conversion']:.2%}")
    
    # Generate synthetic sales
    print("\n📈 Synthetic Sales Data:")
    sales = model.generate_synthetic_sales(num_days=30)
    print(sales.head(10))
    print(f"\nTotal Revenue: ${sales['revenue'].sum():,.2f}")
