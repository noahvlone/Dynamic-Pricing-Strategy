"""
Reinforcement Learning Agent for Dynamic Pricing

Uses Stable-Baselines3 PPO algorithm to learn optimal pricing strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
import warnings


class PricingEnvironment(gym.Env):
    """
    Gymnasium environment for dynamic pricing.
    
    State Space:
    - Current stock level (normalized)
    - Day of week (one-hot encoded, 7 dims)
    - Current price ratio (price / base_price)
    - Competitor price ratio
    - Recent demand (moving average)
    - Month seasonality index
    
    Action Space:
    - Discrete: 0 = decrease price, 1 = maintain, 2 = increase price
    - Or Continuous: Price change percentage [-20%, +20%]
    
    Reward:
    - Profit generated: (price - cost) * demand
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        base_price: float = 100.0,
        cost: float = 40.0,
        base_demand: float = 100.0,
        elasticity: float = -1.5,
        initial_stock: int = 1000,
        episode_length: int = 30,
        price_step_pct: float = 0.05,
        min_price_mult: float = 0.5,
        max_price_mult: float = 2.0,
        use_continuous_action: bool = False,
        seasonal_multipliers: Dict[int, float] = None
    ):
        """
        Initialize the pricing environment.
        
        Args:
            base_price: Reference price point
            cost: Cost of goods sold
            base_demand: Base demand at reference price
            elasticity: Price elasticity of demand
            initial_stock: Starting inventory
            episode_length: Number of days per episode
            price_step_pct: Price change step (for discrete actions)
            min_price_mult: Minimum price as multiplier of base
            max_price_mult: Maximum price as multiplier of base
            use_continuous_action: Use continuous action space
            seasonal_multipliers: Dict mapping month -> demand multiplier
        """
        super().__init__()
        
        self.base_price = base_price
        self.cost = cost
        self.base_demand = base_demand
        self.elasticity = elasticity
        self.initial_stock = initial_stock
        self.episode_length = episode_length
        self.price_step_pct = price_step_pct
        self.min_price = base_price * min_price_mult
        self.max_price = base_price * max_price_mult
        self.use_continuous_action = use_continuous_action
        
        # Seasonal multipliers (default: slight variation by month)
        self.seasonal_multipliers = seasonal_multipliers or {
            1: 0.9, 2: 0.85, 3: 0.95, 4: 1.0, 5: 1.05, 6: 1.1,
            7: 1.05, 8: 1.0, 9: 1.0, 10: 1.05, 11: 1.3, 12: 1.4
        }
        
        # Observation space: [stock_norm, day_of_week(7), price_ratio, 
        #                     competitor_ratio, recent_demand, seasonal]
        # Total: 1 + 7 + 1 + 1 + 1 + 1 = 12 dimensions
        self.observation_space = spaces.Box(
            low=0, high=10, shape=(12,), dtype=np.float32
        )
        
        # Action space
        if use_continuous_action:
            # Continuous: price change as percentage
            self.action_space = spaces.Box(
                low=-0.2, high=0.2, shape=(1,), dtype=np.float32
            )
        else:
            # Discrete: decrease, maintain, increase
            self.action_space = spaces.Discrete(3)
        
        # State variables
        self.current_step = 0
        self.current_price = base_price
        self.stock = initial_stock
        self.total_profit = 0.0
        self.recent_demands: List[float] = []
        self.competitor_price = base_price  # Simulated competitor
        
        # History for analysis
        self.history: List[Dict] = []
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation."""
        # Normalize stock
        stock_norm = self.stock / self.initial_stock
        
        # Day of week one-hot (current_step % 7)
        day_of_week = self.current_step % 7
        dow_onehot = np.zeros(7)
        dow_onehot[day_of_week] = 1
        
        # Price ratio
        price_ratio = self.current_price / self.base_price
        
        # Competitor price ratio
        competitor_ratio = self.competitor_price / self.base_price
        
        # Recent demand (moving average)
        recent_demand = (
            np.mean(self.recent_demands[-5:]) / self.base_demand
            if self.recent_demands else 1.0
        )
        
        # Seasonal index
        month = ((self.current_step // 30) % 12) + 1
        seasonal = self.seasonal_multipliers.get(month, 1.0)
        
        obs = np.concatenate([
            [stock_norm],
            dow_onehot,
            [price_ratio, competitor_ratio, recent_demand, seasonal]
        ]).astype(np.float32)
        
        return obs
    
    def _calculate_demand(self, price: float) -> float:
        """Calculate demand based on price and other factors."""
        # Base demand from elasticity
        demand_ratio = np.power(price / self.base_price, self.elasticity)
        demand = self.base_demand * demand_ratio
        
        # Apply seasonal multiplier
        month = ((self.current_step // 30) % 12) + 1
        demand *= self.seasonal_multipliers.get(month, 1.0)
        
        # Weekend boost
        if self.current_step % 7 >= 5:
            demand *= 1.15
        
        # Competitor impact (if our price is much higher, demand drops)
        price_diff = (price - self.competitor_price) / self.competitor_price
        if price_diff > 0.1:
            demand *= (1 - price_diff * 0.5)
        
        # Add noise
        noise = np.random.normal(1.0, 0.1)
        demand = max(0, demand * noise)
        
        return demand
    
    def _update_competitor_price(self):
        """Simulate competitor price changes."""
        # Competitor makes random price changes
        change = np.random.uniform(-0.03, 0.03)
        self.competitor_price = np.clip(
            self.competitor_price * (1 + change),
            self.min_price,
            self.max_price
        )
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Price change action
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Parse action
        if self.use_continuous_action:
            price_change_pct = float(action[0])
        else:
            # Discrete: 0 = decrease, 1 = maintain, 2 = increase
            if action == 0:
                price_change_pct = -self.price_step_pct
            elif action == 2:
                price_change_pct = self.price_step_pct
            else:
                price_change_pct = 0
        
        # Update price
        new_price = self.current_price * (1 + price_change_pct)
        new_price = np.clip(new_price, self.min_price, self.max_price)
        self.current_price = new_price
        
        # Calculate demand and sales
        demand = self._calculate_demand(new_price)
        actual_sales = min(demand, self.stock)
        
        # Update stock
        self.stock -= int(actual_sales)
        
        # Calculate profit (reward)
        profit = (new_price - self.cost) * actual_sales
        self.total_profit += profit
        
        # Update history
        self.recent_demands.append(demand)
        if len(self.recent_demands) > 30:
            self.recent_demands.pop(0)
        
        # Update competitor
        self._update_competitor_price()
        
        # Store step history
        self.history.append({
            "step": self.current_step,
            "price": new_price,
            "demand": demand,
            "sales": actual_sales,
            "profit": profit,
            "stock": self.stock,
            "competitor_price": self.competitor_price
        })
        
        self.current_step += 1
        
        # Check termination
        terminated = (
            self.current_step >= self.episode_length or
            self.stock <= 0
        )
        
        # Reward shaping: prefer smooth price changes
        smoothness_penalty = abs(price_change_pct) * 0.1
        reward = profit - smoothness_penalty
        
        info = {
            "price": new_price,
            "demand": demand,
            "sales": actual_sales,
            "profit": profit,
            "total_profit": self.total_profit
        }
        
        return self._get_observation(), reward, terminated, False, info
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset the environment."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_price = self.base_price
        self.stock = self.initial_stock
        self.total_profit = 0.0
        self.recent_demands = []
        self.competitor_price = self.base_price
        self.history = []
        
        return self._get_observation(), {}
    
    def render(self, mode: str = "human"):
        """Render current state."""
        if mode == "human":
            print(f"Step {self.current_step}: Price=${self.current_price:.2f}, "
                  f"Stock={self.stock}, Profit=${self.total_profit:.2f}")


class TrainingCallback(BaseCallback):
    """Callback for logging training progress."""
    
    def __init__(self, verbose: int = 0, log_interval: int = 1000):
        super().__init__(verbose)
        self.log_interval = log_interval
        self.episode_rewards = []
    
    def _on_step(self) -> bool:
        if self.n_calls % self.log_interval == 0:
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean(
                    [ep["r"] for ep in self.model.ep_info_buffer]
                )
                print(f"Step {self.n_calls}: Mean reward = {mean_reward:.2f}")
        return True


class PricingRLAgent:
    """
    Reinforcement Learning agent for dynamic pricing.
    
    Uses PPO (Proximal Policy Optimization) from Stable-Baselines3.
    """
    
    def __init__(
        self,
        algorithm: str = "PPO",
        learning_rate: float = 0.0003,
        n_steps: int = 2048,
        batch_size: int = 64,
        gamma: float = 0.99,
        ent_coef: float = 0.01,
        use_continuous_action: bool = False,
        **env_kwargs
    ):
        """
        Initialize the RL agent.
        
        Args:
            algorithm: "PPO" or "A2C"
            learning_rate: Learning rate
            n_steps: Steps per update
            batch_size: Batch size for training
            gamma: Discount factor
            ent_coef: Entropy coefficient
            use_continuous_action: Use continuous action space
            **env_kwargs: Arguments for PricingEnvironment
        """
        self.algorithm = algorithm
        self.hyperparams = {
            "learning_rate": learning_rate,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "gamma": gamma,
            "ent_coef": ent_coef
        }
        self.use_continuous_action = use_continuous_action
        self.env_kwargs = env_kwargs
        
        self.env: Optional[PricingEnvironment] = None
        self.model: Optional[PPO] = None
        self.is_trained = False
        self.training_history: List[Dict] = []
    
    def _create_env(self) -> PricingEnvironment:
        """Create the pricing environment."""
        return PricingEnvironment(
            use_continuous_action=self.use_continuous_action,
            **self.env_kwargs
        )
    
    def train(
        self,
        total_timesteps: int = 100000,
        verbose: int = 1,
        log_interval: int = 10000
    ) -> Dict:
        """
        Train the RL agent.
        
        Args:
            total_timesteps: Total training steps
            verbose: Verbosity level
            log_interval: Steps between logs
            
        Returns:
            Dictionary with training metrics
        """
        print(f"🤖 Training {self.algorithm} agent...")
        print(f"   Total timesteps: {total_timesteps:,}")
        
        # Create environment
        self.env = self._create_env()
        vec_env = DummyVecEnv([lambda: self._create_env()])
        
        # Create model
        ModelClass = PPO if self.algorithm == "PPO" else A2C
        self.model = ModelClass(
            "MlpPolicy",
            vec_env,
            learning_rate=self.hyperparams["learning_rate"],
            n_steps=self.hyperparams["n_steps"],
            batch_size=self.hyperparams["batch_size"],
            gamma=self.hyperparams["gamma"],
            ent_coef=self.hyperparams["ent_coef"],
            verbose=verbose
        )
        
        # Train
        callback = TrainingCallback(log_interval=log_interval)
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
        
        self.is_trained = True
        
        # Evaluate
        print("\n📊 Evaluating trained agent...")
        mean_reward, std_reward = evaluate_policy(
            self.model, vec_env, n_eval_episodes=10
        )
        
        print(f"✅ Training complete!")
        print(f"   Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
        
        return {
            "mean_reward": mean_reward,
            "std_reward": std_reward,
            "total_timesteps": total_timesteps
        }
    
    def predict_price_action(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> Tuple[int, np.ndarray]:
        """
        Predict optimal price action for given state.
        
        Args:
            observation: Current state
            deterministic: Use deterministic policy
            
        Returns:
            Tuple of (action, next_state_probabilities)
        """
        if not self.is_trained:
            raise ValueError("Agent not trained. Call train() first.")
        
        action, _states = self.model.predict(
            observation, deterministic=deterministic
        )
        return action, _states
    
    def simulate_episode(
        self,
        render: bool = False
    ) -> Dict:
        """
        Run a simulation episode using trained policy.
        
        Args:
            render: Print each step
            
        Returns:
            Dictionary with episode results
        """
        if not self.is_trained:
            raise ValueError("Agent not trained. Call train() first.")
        
        env = self._create_env()
        obs, _ = env.reset()
        
        total_reward = 0
        done = False
        
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            total_reward += reward
            
            if render:
                env.render()
        
        return {
            "total_profit": env.total_profit,
            "total_reward": total_reward,
            "final_stock": env.stock,
            "episode_length": env.current_step,
            "history": pd.DataFrame(env.history)
        }
    
    def compare_with_static(
        self,
        num_episodes: int = 10
    ) -> pd.DataFrame:
        """
        Compare RL agent with static pricing baseline.
        
        Args:
            num_episodes: Number of episodes to simulate
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for i in range(num_episodes):
            # RL agent
            rl_result = self.simulate_episode()
            
            # Static pricing baseline
            static_env = self._create_env()
            obs, _ = static_env.reset()
            done = False
            
            while not done:
                # Always maintain price (action = 1)
                obs, _, done, _, _ = static_env.step(1)
            
            results.append({
                "episode": i + 1,
                "rl_profit": rl_result["total_profit"],
                "static_profit": static_env.total_profit,
                "improvement_pct": (
                    (rl_result["total_profit"] - static_env.total_profit) /
                    static_env.total_profit * 100
                    if static_env.total_profit > 0 else 0
                )
            })
        
        df = pd.DataFrame(results)
        
        print("\n📊 RL vs Static Pricing Comparison:")
        print(f"   Mean RL Profit: ${df['rl_profit'].mean():,.2f}")
        print(f"   Mean Static Profit: ${df['static_profit'].mean():,.2f}")
        print(f"   Mean Improvement: {df['improvement_pct'].mean():.1f}%")
        
        return df
    
    def save(self, filepath: str) -> None:
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError("No trained model to save.")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)
        print(f"💾 Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load a trained model."""
        self.env = self._create_env()
        ModelClass = PPO if self.algorithm == "PPO" else A2C
        self.model = ModelClass.load(filepath)
        self.is_trained = True
        print(f"📂 Model loaded from {filepath}")


if __name__ == "__main__":
    # Example: Train and evaluate RL agent
    print("🚀 Dynamic Pricing RL Agent Demo\n")
    
    # Create agent with custom parameters
    agent = PricingRLAgent(
        algorithm="PPO",
        base_price=100.0,
        cost=40.0,
        base_demand=100.0,
        elasticity=-1.5,
        episode_length=30
    )
    
    # Train
    metrics = agent.train(total_timesteps=50000, verbose=0)
    
    # Compare with baseline
    comparison = agent.compare_with_static(num_episodes=10)
    
    # Simulate one episode
    print("\n🎮 Sample Episode:")
    result = agent.simulate_episode(render=True)
    print(f"\nFinal Profit: ${result['total_profit']:.2f}")
