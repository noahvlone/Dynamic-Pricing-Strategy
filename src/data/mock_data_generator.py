"""
Mock Data Generator for Dynamic Pricing

Generates realistic product and sales data for development and testing
without requiring API calls.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import random


class MockDataGenerator:
    """
    Generates realistic mock data for dynamic pricing analysis.
    
    Features:
    - Realistic product catalogs with price distributions
    - Time-series sales data with seasonal patterns
    - Competitor pricing simulation
    - Demand elasticity modeling
    """
    
    # Product templates by category
    PRODUCT_TEMPLATES = {
        "electronics": {
            "prefixes": ["Samsung", "Apple", "Sony", "LG", "Xiaomi", "Huawei"],
            "products": [
                "Smartphone 128GB", "Wireless Earbuds", "Smart Watch",
                "Tablet 10.5\"", "Laptop 15\"", "Bluetooth Speaker",
                "Power Bank 20000mAh", "USB-C Charger", "Webcam HD",
                "Mechanical Keyboard"
            ],
            "base_price_range": (50, 1500),
            "elasticity_range": (-2.5, -1.2),
            "margin_range": (0.15, 0.35)
        },
        "fashion": {
            "prefixes": ["Nike", "Adidas", "Zara", "H&M", "Uniqlo", "Levi's"],
            "products": [
                "Running Shoes", "Casual Sneakers", "Denim Jacket",
                "Cotton T-Shirt", "Slim Fit Jeans", "Hoodie",
                "Leather Belt", "Canvas Backpack", "Sunglasses",
                "Sports Cap"
            ],
            "base_price_range": (20, 300),
            "elasticity_range": (-3.0, -1.5),
            "margin_range": (0.40, 0.65)
        },
        "skincare": {
            "prefixes": ["L'Oreal", "Nivea", "Neutrogena", "CeraVe", "The Ordinary", "Clinique"],
            "products": [
                "Moisturizing Cream 50ml", "Facial Cleanser", "Sunscreen SPF50",
                "Anti-Aging Serum", "Eye Cream", "Face Mask Set",
                "Vitamin C Serum", "Hyaluronic Acid", "Retinol Cream",
                "Lip Balm Set"
            ],
            "base_price_range": (10, 150),
            "elasticity_range": (-1.8, -0.8),
            "margin_range": (0.50, 0.75)
        },
        "furniture": {
            "prefixes": ["IKEA", "Wayfair", "Ashley", "West Elm", "CB2", "Pottery Barn"],
            "products": [
                "Office Chair Ergonomic", "Standing Desk", "Bookshelf 5-Tier",
                "Coffee Table", "Sofa 3-Seater", "Dining Table Set",
                "Bed Frame Queen", "Nightstand", "TV Stand",
                "Storage Ottoman"
            ],
            "base_price_range": (50, 2000),
            "elasticity_range": (-1.5, -0.6),
            "margin_range": (0.25, 0.50)
        }
    }
    
    # Seasonal multipliers (1.0 = normal, >1.0 = higher demand)
    SEASONAL_PATTERNS = {
        "electronics": {
            11: 1.3,  # Black Friday
            12: 1.5,  # Christmas
            1: 0.8,   # Post-holiday slump
            6: 1.1,   # Summer sales
        },
        "fashion": {
            3: 1.2,   # Spring collection
            6: 1.3,   # Summer sale
            9: 1.2,   # Back to school
            11: 1.4,  # Black Friday
            12: 1.3,
        },
        "skincare": {
            5: 1.2,   # Mother's Day
            6: 1.1,   # Summer skincare
            11: 1.3,  # Holiday gifts
            12: 1.4,
        },
        "furniture": {
            1: 1.2,   # New Year, new home
            5: 1.3,   # Memorial Day sales
            7: 1.1,   # Summer clearance
            11: 1.4,  # Black Friday
        }
    }
    
    def __init__(self, seed: int = 42):
        """
        Initialize the mock data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
    
    def generate_product_catalog(
        self,
        categories: Optional[List[str]] = None,
        products_per_category: int = 20
    ) -> pd.DataFrame:
        """
        Generate a product catalog with realistic prices and attributes.
        
        Args:
            categories: List of categories to include
            products_per_category: Number of products per category
            
        Returns:
            DataFrame with product catalog
        """
        categories = categories or list(self.PRODUCT_TEMPLATES.keys())
        products = []
        
        for category in categories:
            template = self.PRODUCT_TEMPLATES.get(category)
            if not template:
                continue
            
            for i in range(products_per_category):
                prefix = random.choice(template["prefixes"])
                product_name = random.choice(template["products"])
                
                # Generate realistic price
                base_low, base_high = template["base_price_range"]
                base_price = np.random.uniform(base_low, base_high)
                
                # Add some variation
                price_variation = np.random.uniform(0.9, 1.1)
                price = round(base_price * price_variation, 2)
                
                # Generate elasticity
                elast_low, elast_high = template["elasticity_range"]
                elasticity = np.random.uniform(elast_low, elast_high)
                
                # Generate cost (COGS)
                margin_low, margin_high = template["margin_range"]
                margin = np.random.uniform(margin_low, margin_high)
                cost = round(price * (1 - margin), 2)
                
                products.append({
                    "product_id": f"{category[:3].upper()}-{i+1:04d}",
                    "title": f"{prefix} {product_name}",
                    "category": category,
                    "brand": prefix,
                    "base_price": price,
                    "current_price": price,
                    "cost": cost,
                    "margin": margin,
                    "elasticity": round(elasticity, 2),
                    "base_demand": int(np.random.uniform(50, 500)),
                    "rating": round(np.random.uniform(3.5, 5.0), 1),
                    "reviews": int(np.random.exponential(100))
                })
        
        return pd.DataFrame(products)
    
    def generate_sales_history(
        self,
        product_catalog: pd.DataFrame,
        days: int = 365,
        start_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Generate historical sales data with realistic patterns.
        
        Args:
            product_catalog: Product catalog DataFrame
            days: Number of days of history
            start_date: Start date for the history
            
        Returns:
            DataFrame with daily sales records
        """
        start_date = start_date or datetime.now() - timedelta(days=days)
        sales_records = []
        
        for _, product in product_catalog.iterrows():
            category = product["category"]
            base_demand = product["base_demand"]
            elasticity = product["elasticity"]
            base_price = product["base_price"]
            cost = product["cost"]
            
            # Generate daily data
            for day in range(days):
                current_date = start_date + timedelta(days=day)
                month = current_date.month
                weekday = current_date.weekday()
                
                # Apply seasonal multiplier
                seasonal_mult = self.SEASONAL_PATTERNS.get(
                    category, {}
                ).get(month, 1.0)
                
                # Weekend effect (higher for fashion/skincare)
                weekend_mult = 1.0
                if weekday >= 5:  # Weekend
                    if category in ["fashion", "skincare"]:
                        weekend_mult = 1.2
                    else:
                        weekend_mult = 1.1
                
                # Random price variation (simulating dynamic pricing)
                price_change = np.random.uniform(-0.15, 0.15)
                current_price = round(base_price * (1 + price_change), 2)
                
                # Calculate demand based on price change and elasticity
                # demand_change = elasticity * price_change
                demand_mult = 1 + elasticity * price_change
                
                # Apply all multipliers
                expected_demand = (
                    base_demand * demand_mult * seasonal_mult * weekend_mult
                )
                
                # Add random noise and ensure positive
                actual_demand = max(0, int(
                    np.random.poisson(max(1, expected_demand))
                ))
                
                # Calculate revenue and profit
                revenue = round(actual_demand * current_price, 2)
                profit = round(actual_demand * (current_price - cost), 2)
                
                sales_records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "product_id": product["product_id"],
                    "category": category,
                    "price": current_price,
                    "cost": cost,
                    "demand": actual_demand,
                    "revenue": revenue,
                    "profit": profit,
                    "day_of_week": weekday,
                    "month": month,
                    "is_weekend": weekday >= 5
                })
        
        df = pd.DataFrame(sales_records)
        df["date"] = pd.to_datetime(df["date"])
        return df
    
    def generate_competitor_prices(
        self,
        product_catalog: pd.DataFrame,
        num_competitors: int = 3
    ) -> pd.DataFrame:
        """
        Generate competitor pricing data.
        
        Args:
            product_catalog: Product catalog DataFrame
            num_competitors: Number of competitors to simulate
            
        Returns:
            DataFrame with competitor prices
        """
        competitor_names = [
            "Amazon", "Walmart", "Target", "Best Buy", "eBay"
        ][:num_competitors]
        
        records = []
        for _, product in product_catalog.iterrows():
            base_price = product["base_price"]
            
            for competitor in competitor_names:
                # Competitors have different pricing strategies
                price_diff = np.random.uniform(-0.2, 0.2)
                competitor_price = round(base_price * (1 + price_diff), 2)
                
                records.append({
                    "product_id": product["product_id"],
                    "competitor": competitor,
                    "price": competitor_price,
                    "price_diff_pct": round(price_diff * 100, 1)
                })
        
        return pd.DataFrame(records)
    
    def generate_complete_dataset(
        self,
        categories: Optional[List[str]] = None,
        products_per_category: int = 20,
        days_history: int = 365
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate a complete dataset for dynamic pricing analysis.
        
        Args:
            categories: Categories to include
            products_per_category: Products per category
            days_history: Days of sales history
            
        Returns:
            Dictionary with catalog, sales, and competitor DataFrames
        """
        print("📦 Generating product catalog...")
        catalog = self.generate_product_catalog(
            categories, products_per_category
        )
        
        print("📈 Generating sales history...")
        sales = self.generate_sales_history(catalog, days_history)
        
        print("🏪 Generating competitor prices...")
        competitors = self.generate_competitor_prices(catalog)
        
        print(f"✅ Generated:")
        print(f"   - {len(catalog)} products")
        print(f"   - {len(sales)} sales records")
        print(f"   - {len(competitors)} competitor price points")
        
        return {
            "catalog": catalog,
            "sales": sales,
            "competitors": competitors
        }


if __name__ == "__main__":
    # Example usage
    generator = MockDataGenerator(seed=42)
    
    # Generate complete dataset
    data = generator.generate_complete_dataset(
        categories=["electronics", "fashion", "skincare", "furniture"],
        products_per_category=10,
        days_history=90
    )
    
    # Display samples
    print("\n📋 Catalog Sample:")
    print(data["catalog"][["product_id", "title", "base_price", "elasticity"]].head())
    
    print("\n📊 Sales Sample:")
    print(data["sales"][["date", "product_id", "price", "demand", "profit"]].head())
