"""
Exploratory Data Analysis Module

Provides comprehensive EDA tools for dynamic pricing analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
import warnings


class EDAAnalyzer:
    """
    Exploratory Data Analysis for dynamic pricing.
    
    Features:
    - Seasonal trend detection
    - Price-demand correlation analysis
    - Competitor price impact
    - Product category segmentation
    """
    
    def __init__(self):
        """Initialize the EDA analyzer."""
        pass
    
    def get_summary_statistics(
        self,
        sales_data: pd.DataFrame
    ) -> Dict:
        """
        Calculate summary statistics for sales data.
        
        Args:
            sales_data: Sales DataFrame
            
        Returns:
            Dictionary with summary statistics
        """
        return {
            "total_records": len(sales_data),
            "date_range": {
                "start": sales_data["date"].min(),
                "end": sales_data["date"].max()
            },
            "price": {
                "mean": round(sales_data["price"].mean(), 2),
                "median": round(sales_data["price"].median(), 2),
                "std": round(sales_data["price"].std(), 2),
                "min": round(sales_data["price"].min(), 2),
                "max": round(sales_data["price"].max(), 2)
            },
            "demand": {
                "mean": round(sales_data["demand"].mean(), 2),
                "median": round(sales_data["demand"].median(), 2),
                "std": round(sales_data["demand"].std(), 2),
                "total": int(sales_data["demand"].sum())
            },
            "revenue": {
                "total": round(sales_data["revenue"].sum(), 2),
                "mean_daily": round(sales_data["revenue"].mean(), 2)
            },
            "profit": {
                "total": round(sales_data["profit"].sum(), 2),
                "mean_daily": round(sales_data["profit"].mean(), 2)
            },
            "categories": sales_data["category"].nunique(),
            "products": sales_data["product_id"].nunique()
        }
    
    def analyze_seasonal_trends(
        self,
        sales_data: pd.DataFrame,
        time_granularity: str = "month"
    ) -> pd.DataFrame:
        """
        Analyze seasonal trends in the data.
        
        Args:
            sales_data: Sales DataFrame
            time_granularity: 'day', 'week', 'month'
            
        Returns:
            DataFrame with seasonal metrics
        """
        df = sales_data.copy()
        df["date"] = pd.to_datetime(df["date"])
        
        if time_granularity == "day":
            df["period"] = df["date"].dt.dayofweek
            period_names = {
                0: "Monday", 1: "Tuesday", 2: "Wednesday",
                3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"
            }
        elif time_granularity == "week":
            df["period"] = df["date"].dt.isocalendar().week
            period_names = {i: f"Week {i}" for i in range(1, 54)}
        else:  # month
            df["period"] = df["date"].dt.month
            period_names = {
                1: "January", 2: "February", 3: "March",
                4: "April", 5: "May", 6: "June",
                7: "July", 8: "August", 9: "September",
                10: "October", 11: "November", 12: "December"
            }
        
        # Aggregate by period
        seasonal = df.groupby("period").agg({
            "demand": ["mean", "sum", "std"],
            "revenue": ["mean", "sum"],
            "profit": ["mean", "sum"],
            "price": "mean"
        }).reset_index()
        
        # Flatten column names
        seasonal.columns = [
            "period", "avg_demand", "total_demand", "demand_std",
            "avg_revenue", "total_revenue", "avg_profit", "total_profit",
            "avg_price"
        ]
        
        # Add period names
        seasonal["period_name"] = seasonal["period"].map(period_names)
        
        # Calculate demand index (relative to mean)
        mean_demand = seasonal["avg_demand"].mean()
        seasonal["demand_index"] = (
            seasonal["avg_demand"] / mean_demand
        ).round(3)
        
        return seasonal
    
    def analyze_price_demand_correlation(
        self,
        sales_data: pd.DataFrame,
        by_category: bool = True
    ) -> pd.DataFrame:
        """
        Analyze correlation between price and demand.
        
        Args:
            sales_data: Sales DataFrame
            by_category: Whether to analyze by category
            
        Returns:
            DataFrame with correlation analysis
        """
        results = []
        
        if by_category:
            groups = sales_data.groupby("category")
        else:
            groups = [("all", sales_data)]
        
        for name, group in groups:
            # Pearson correlation
            pearson_corr, pearson_p = stats.pearsonr(
                group["price"], group["demand"]
            )
            
            # Spearman correlation (rank-based)
            spearman_corr, spearman_p = stats.spearmanr(
                group["price"], group["demand"]
            )
            
            results.append({
                "category": name,
                "pearson_correlation": round(pearson_corr, 4),
                "pearson_p_value": round(pearson_p, 6),
                "spearman_correlation": round(spearman_corr, 4),
                "spearman_p_value": round(spearman_p, 6),
                "n_observations": len(group),
                "correlation_strength": self._interpret_correlation(pearson_corr)
            })
        
        return pd.DataFrame(results)
    
    @staticmethod
    def _interpret_correlation(corr: float) -> str:
        """Interpret correlation strength."""
        abs_corr = abs(corr)
        if abs_corr >= 0.7:
            strength = "Strong"
        elif abs_corr >= 0.4:
            strength = "Moderate"
        elif abs_corr >= 0.2:
            strength = "Weak"
        else:
            strength = "Very Weak"
        
        direction = "Negative" if corr < 0 else "Positive"
        return f"{strength} {direction}"
    
    def analyze_day_of_week_patterns(
        self,
        sales_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze patterns by day of week.
        
        Args:
            sales_data: Sales DataFrame
            
        Returns:
            DataFrame with day of week analysis
        """
        df = sales_data.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_name"] = df["date"].dt.day_name()
        
        dow_analysis = df.groupby(["day_of_week", "day_name"]).agg({
            "demand": ["mean", "sum"],
            "revenue": "sum",
            "profit": "sum",
            "price": "mean"
        }).reset_index()
        
        dow_analysis.columns = [
            "day_of_week", "day_name", "avg_demand", "total_demand",
            "total_revenue", "total_profit", "avg_price"
        ]
        
        # Add weekend flag
        dow_analysis["is_weekend"] = dow_analysis["day_of_week"] >= 5
        
        return dow_analysis.sort_values("day_of_week")
    
    def analyze_competitor_impact(
        self,
        sales_data: pd.DataFrame,
        competitor_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze impact of competitor pricing on sales.
        
        Args:
            sales_data: Sales DataFrame
            competitor_data: Competitor prices DataFrame
            
        Returns:
            DataFrame with competitor impact analysis
        """
        # Calculate average competitor price per product
        avg_competitor = competitor_data.groupby("product_id").agg({
            "price": ["mean", "min", "max"]
        }).reset_index()
        avg_competitor.columns = [
            "product_id", "avg_competitor_price",
            "min_competitor_price", "max_competitor_price"
        ]
        
        # Merge with sales data
        merged = sales_data.merge(avg_competitor, on="product_id", how="left")
        
        # Calculate price position
        merged["price_vs_competitor"] = (
            (merged["price"] - merged["avg_competitor_price"]) /
            merged["avg_competitor_price"] * 100
        ).round(2)
        
        # Analyze by price position
        merged["price_position"] = pd.cut(
            merged["price_vs_competitor"],
            bins=[-100, -10, -2, 2, 10, 100],
            labels=["Much Lower", "Lower", "Competitive", "Higher", "Much Higher"]
        )
        
        impact = merged.groupby("price_position", observed=True).agg({
            "demand": "mean",
            "revenue": "sum",
            "profit": "sum"
        }).reset_index()
        
        impact.columns = [
            "price_position", "avg_demand", "total_revenue", "total_profit"
        ]
        
        return impact
    
    def segment_products(
        self,
        catalog: pd.DataFrame,
        sales_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Segment products based on performance metrics.
        
        Uses RFM-like approach:
        - Recency: Days since last sale
        - Frequency: Number of sales days
        - Monetary: Total revenue
        
        Args:
            catalog: Product catalog DataFrame
            sales_data: Sales DataFrame
            
        Returns:
            DataFrame with product segments
        """
        # Calculate metrics per product
        product_metrics = sales_data.groupby("product_id").agg({
            "date": ["max", "count"],
            "revenue": "sum",
            "demand": "sum",
            "profit": "sum"
        }).reset_index()
        
        product_metrics.columns = [
            "product_id", "last_sale", "sale_days",
            "total_revenue", "total_demand", "total_profit"
        ]
        
        # Calculate recency (days since last sale)
        max_date = pd.to_datetime(sales_data["date"]).max()
        product_metrics["recency"] = (
            max_date - pd.to_datetime(product_metrics["last_sale"])
        ).dt.days
        
        # Create segments based on quartiles
        for metric in ["recency", "sale_days", "total_revenue"]:
            product_metrics[f"{metric}_quartile"] = pd.qcut(
                product_metrics[metric],
                q=4,
                labels=["Q1", "Q2", "Q3", "Q4"],
                duplicates="drop"
            )
        
        # Assign segments
        def assign_segment(row):
            if row["total_revenue"] > product_metrics["total_revenue"].median():
                if row["sale_days"] > product_metrics["sale_days"].median():
                    return "Star"
                else:
                    return "Cash Cow"
            else:
                if row["sale_days"] > product_metrics["sale_days"].median():
                    return "Question Mark"
                else:
                    return "Dog"
        
        product_metrics["segment"] = product_metrics.apply(
            assign_segment, axis=1
        )
        
        # Merge with catalog info
        result = product_metrics.merge(
            catalog[["product_id", "title", "category", "base_price"]],
            on="product_id",
            how="left"
        )
        
        return result
    
    def identify_price_anomalies(
        self,
        sales_data: pd.DataFrame,
        threshold_std: float = 2.0
    ) -> pd.DataFrame:
        """
        Identify price anomalies in the data.
        
        Args:
            sales_data: Sales DataFrame
            threshold_std: Standard deviations for anomaly detection
            
        Returns:
            DataFrame with flagged anomalies
        """
        df = sales_data.copy()
        
        # Calculate z-scores by product
        df["price_z_score"] = df.groupby("product_id")["price"].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
        )
        
        df["demand_z_score"] = df.groupby("product_id")["demand"].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
        )
        
        # Flag anomalies
        df["is_price_anomaly"] = abs(df["price_z_score"]) > threshold_std
        df["is_demand_anomaly"] = abs(df["demand_z_score"]) > threshold_std
        
        # Return only anomalies
        anomalies = df[
            df["is_price_anomaly"] | df["is_demand_anomaly"]
        ].copy()
        
        return anomalies
    
    def generate_eda_report(
        self,
        catalog: pd.DataFrame,
        sales_data: pd.DataFrame,
        competitor_data: pd.DataFrame = None
    ) -> Dict:
        """
        Generate a comprehensive EDA report.
        
        Args:
            catalog: Product catalog DataFrame
            sales_data: Sales DataFrame
            competitor_data: Optional competitor DataFrame
            
        Returns:
            Dictionary with complete EDA results
        """
        report = {
            "summary": self.get_summary_statistics(sales_data),
            "seasonal_monthly": self.analyze_seasonal_trends(
                sales_data, "month"
            ).to_dict("records"),
            "day_of_week": self.analyze_day_of_week_patterns(
                sales_data
            ).to_dict("records"),
            "correlations": self.analyze_price_demand_correlation(
                sales_data
            ).to_dict("records"),
            "product_segments": self.segment_products(
                catalog, sales_data
            ).to_dict("records")
        }
        
        if competitor_data is not None:
            report["competitor_impact"] = self.analyze_competitor_impact(
                sales_data, competitor_data
            ).to_dict("records")
        
        return report


if __name__ == "__main__":
    # Example usage
    from src.data import MockDataGenerator
    
    # Generate mock data
    generator = MockDataGenerator()
    data = generator.generate_complete_dataset(days_history=180)
    
    # Run EDA
    eda = EDAAnalyzer()
    
    # Summary statistics
    print("📊 Summary Statistics:")
    summary = eda.get_summary_statistics(data["sales"])
    print(f"   Total Records: {summary['total_records']}")
    print(f"   Total Revenue: ${summary['revenue']['total']:,.2f}")
    print(f"   Total Profit: ${summary['profit']['total']:,.2f}")
    
    # Seasonal trends
    print("\n📅 Monthly Trends:")
    monthly = eda.analyze_seasonal_trends(data["sales"], "month")
    print(monthly[["period_name", "avg_demand", "demand_index"]].head())
    
    # Correlations
    print("\n🔗 Price-Demand Correlations:")
    correlations = eda.analyze_price_demand_correlation(data["sales"])
    print(correlations)
