"""
================================================================================
BIRLA INSTITUTE OF TECHNOLOGY AND SCIENCE, PILANI
DEEP REINFORCEMENT LEARNING - LAB ASSIGNMENT 1
PART 1: MULTI-ARMED BANDIT (MAB)
Adaptive Treatment Recommendation System
Group Number: 146
================================================================================
Author: Deep RL Student
Date: 2026
Objective: Implement multiple MAB strategies and perform comparative analysis
================================================================================
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1.1: DATASET CREATION AND CONFIGURATION
# ============================================================================

class MABEnvironment:
    """
    Synthetic patient-treatment environment for Multi-Armed Bandit learning.
    
    This class simulates a hospital scenario where:
    - Multiple medicines (arms) are available
    - Each patient has inherent disease severity
    - Treatment outcomes are stochastic based on medicine effectiveness
    - Rewards are modified by patient severity
    """
    
    def __init__(self, group_id: int = 146):
        """
        Initialize MAB environment with group-specific parameters.
        
        Args:
            group_id (int): Group number to ensure reproducibility
        """
        self.group_id = group_id
        
        # Set seeds for reproducibility
        random.seed(group_id)
        np.random.seed(group_id)
        
        # Calculate number of medicines based on group ID
        # K = (G mod 3) + 5
        self.num_medicines = (group_id % 3) + 5
        
        # Calculate hidden success probability for each medicine
        # P_i = 0.4 + ((G + i) mod 6) * 0.07
        self.success_probabilities = [
            0.4 + ((group_id + i) % 6) * 0.07 
            for i in range(self.num_medicines)
        ]
        
        # Initialize dataset
        self.dataset = self._create_dataset()
        
    def _create_dataset(self) -> pd.DataFrame:
        """
        Create synthetic dataset with 1000 patient records.
        
        Dataset schema:
        - patient_id: Patient index (0-999)
        - severity_score: Disease severity (1-5)
        - assigned_medicine: Medicine selected by algorithm (populated during execution)
        - clinical_outcome: Binary recovery result (0/1)
        - utility_score: Final reward after severity adjustment
        
        Returns:
            pd.DataFrame: Dataset with 1000 patient records
        """
        dataset = pd.DataFrame({
            'patient_id': range(1000),
            'severity_score': [(patient_id % 5) + 1 for patient_id in range(1000)],
            'assigned_medicine': -1,
            'clinical_outcome': -1,
            'utility_score': -1.0
        })
        
        return dataset
    
    def get_clinical_outcome(self, medicine_idx: int) -> int:
        """
        Simulate clinical outcome for a given medicine.
        
        Outcome is binary: 1 (Recovered) or 0 (Not Recovered)
        Probability depends on medicine's success rate.
        
        Args:
            medicine_idx (int): Index of the selected medicine
            
        Returns:
            int: 1 if patient recovers, 0 otherwise
        """
        success_prob = self.success_probabilities[medicine_idx]
        outcome = np.random.binomial(n=1, p=success_prob)
        return outcome
    
    def calculate_utility_score(self, clinical_outcome: int, severity: int) -> float:
        """
        Calculate utility score (reward) based on outcome and severity.
        
        Formula: UtilityScore = clinical_outcome * (1 - severity/10)
        
        Interpretation:
        - Recovered + mild severity (1) → reward = 0.9
        - Recovered + critical severity (5) → reward = 0.5
        - Not recovered → reward = 0
        
        Args:
            clinical_outcome (int): Binary treatment outcome
            severity (int): Patient disease severity (1-5)
            
        Returns:
            float: Utility score (reward)
        """
        utility = clinical_outcome * (1 - severity / 10)
        return round(utility, 2)
    
    def display_configuration(self):
        """
        Display environment configuration and hidden success probabilities.
        """
        print("\n" + "="*80)
        print("MAB ENVIRONMENT CONFIGURATION - GROUP 146")
        print("="*80)
        print(f"Group Number (G): {self.group_id}")
        print(f"Number of Medicines (K): {self.num_medicines}")
        print(f"Total Patient Records: 1000")
        print("\n" + "-"*80)
        print("HIDDEN SUCCESS PROBABILITIES (P_i)")
        print("-"*80)
        
        for i, prob in enumerate(self.success_probabilities):
            best_indicator = " ← BEST" if prob == max(self.success_probabilities) else ""
            print(f"Medicine {i}: P_{i} = {prob:.2f}{best_indicator}")
        
        print("\n" + "-"*80)
        print("FIRST 10 PATIENT RECORDS (Initial Dataset)")
        print("-"*80)
        print(self.dataset.head(10).to_string(index=False))
        print("\n" + "="*80 + "\n")


# ============================================================================
# PART 1.2: BANDIT STRATEGIES IMPLEMENTATION
# ============================================================================

class BanditStrategy:
    """
    Base class for Multi-Armed Bandit strategies.
    
    Maintains statistics about each arm (medicine):
    - Number of times selected
    - Number of successes
    - Average reward
    """
    
    def __init__(self, num_arms: int):
        """
        Initialize bandit strategy.
        
        Args:
            num_arms (int): Number of available medicines
        """
        self.num_arms = num_arms
        
        # Track statistics for each medicine
        self.arm_counts = np.zeros(num_arms)      # Times arm was selected
        self.arm_rewards = np.zeros(num_arms)     # Total clinical outcome rewards for each arm
        self.arm_successes = np.zeros(num_arms)   # Number of successful outcomes
        
        # Overall tracking
        self.cumulative_reward = 0
        self.iteration = 0
        self.reward_history = []
        self.selection_history = []               # Track which arm was pulled for Q2
        self.step_reward_history = []             # Track per-step utility for Q3
        
    def reset(self):
        """Reset all tracking statistics."""
        self.arm_counts = np.zeros(self.num_arms)
        self.arm_rewards = np.zeros(self.num_arms)
        self.arm_successes = np.zeros(self.num_arms)
        self.cumulative_reward = 0
        self.iteration = 0
        self.reward_history = []
        self.selection_history = []
        self.step_reward_history = []
    
    def select_arm(self) -> int:
        """
        Select an arm based on strategy-specific logic.
        To be implemented by subclasses.
        
        Returns:
            int: Index of selected arm
        """
        raise NotImplementedError
    
    def update(self, arm_idx: int, clinical_outcome: int, utility_score: float):
        """
        Update statistics after receiving reward.
        
        Args:
            arm_idx (int): Index of selected arm
            clinical_outcome (int): Binary clinical outcome used to evaluate true medicine efficacy
            utility_score (float): Final utility score for cumulative reward tracking
        """
        self.arm_counts[arm_idx] += 1
        self.arm_rewards[arm_idx] += clinical_outcome   # Update arm estimates with clinical outcome
        self.cumulative_reward += utility_score         # Track utility score for total reward
        
        self.reward_history.append(self.cumulative_reward)
        self.step_reward_history.append(utility_score)
        self.selection_history.append(arm_idx)
        self.iteration += 1
        
        # Track successes (outcome = 1)
        if clinical_outcome > 0:
            self.arm_successes[arm_idx] += 1
    
    def get_arm_average_reward(self, arm_idx: int) -> float:
        """
        Calculate average reward for an arm.
        
        Args:
            arm_idx (int): Index of arm
            
        Returns:
            float: Average reward (0 if never selected)
        """
        if self.arm_counts[arm_idx] == 0:
            return 0
        return self.arm_rewards[arm_idx] / self.arm_counts[arm_idx]


class ExploitationStrategy(BanditStrategy):
    """
    Immediate Exploitation Strategy (Greedy with Initial Testing)
    
    Policy:
    1. Test each medicine exactly 10 times initially
    2. After testing phase, exploit only the best-performing medicine
    
    This simulates a hospital administrator's approach: once a treatment
    appears best, continue prescribing only that treatment.
    """
    
    def select_arm(self) -> int:
        """
        Select arm using exploitation strategy.
        
        Returns:
            int: Index of selected arm
        """
        # Phase 1: Initial testing (first 70 iterations for 7 medicines × 10)
        if self.iteration < self.num_arms * 10:
            # Cycle through each medicine 10 times
            return self.iteration % self.num_arms
        
        # Phase 2: Pure exploitation
        # Select medicine with highest average reward
        best_arm = np.argmax(self.get_avg_rewards())
        return best_arm
    
    def get_avg_rewards(self) -> np.ndarray:
        """Calculate average rewards for all arms."""
        return np.array([self.get_arm_average_reward(i) for i in range(self.num_arms)])


class EpsilonGreedyStrategy(BanditStrategy):
    """
    Epsilon-Greedy Strategy (Controlled Clinical Trial)
    
    Policy:
    - With probability (1 - epsilon): exploit best medicine
    - With probability epsilon: explore random medicine
    
    This allows occasional testing of other treatments to discover
    hidden opportunities while mostly using the best medicine.
    """
    
    def __init__(self, num_arms: int, epsilon: float = 0.1):
        """
        Initialize epsilon-greedy strategy.
        
        Args:
            num_arms (int): Number of available medicines
            epsilon (float): Exploration probability (default 0.1 = 10%)
        """
        super().__init__(num_arms)
        self.epsilon = epsilon
    
    def select_arm(self) -> int:
        """
        Select arm using epsilon-greedy strategy.
        
        Returns:
            int: Index of selected arm
        """
        # Exploration: select random medicine
        if np.random.random() < self.epsilon:
            return np.random.randint(self.num_arms)
        
        # Exploitation: select best medicine so far
        # If no medicine has been tested, explore
        if np.sum(self.arm_counts) == 0:
            return np.random.randint(self.num_arms)
        
        # Select medicine with highest average reward
        avg_rewards = np.array([
            self.get_arm_average_reward(i) if self.arm_counts[i] > 0 
            else 0 
            for i in range(self.num_arms)
        ])
        
        return np.argmax(avg_rewards)


class UCB1Strategy(BanditStrategy):
    """
    Upper Confidence Bound (UCB1) Strategy (Confidence-Based Selection)
    
    Policy:
    - Treatments with fewer observations are given more chances initially
    - Preference for less-explored treatments decreases as evidence grows
    - Balances exploration and exploitation automatically
    
    UCB1 Formula:
    Q(a) = (average_reward_a) + sqrt(2 * ln(N) / N_a)
    
    Where:
    - Q(a): Upper confidence bound for arm a
    - N: Total selections made so far
    - N_a: Number of times arm a was selected
    """
    
    def select_arm(self) -> int:
        """
        Select arm using UCB1 strategy.
        
        Returns:
            int: Index of selected arm
        """
        # If any arm hasn't been tested yet, test it first
        for i in range(self.num_arms):
            if self.arm_counts[i] == 0:
                return i
        
        # Calculate UCB value for each arm
        total_selections = np.sum(self.arm_counts)
        ucb_values = np.zeros(self.num_arms)
        
        for i in range(self.num_arms):
            avg_reward = self.get_arm_average_reward(i)
            # Fixed: Confidence bonus decreases as arm is explored more, with mathematical factor 2 included
            exploration_bonus = np.sqrt((2 * np.log(total_selections)) / self.arm_counts[i])
            ucb_values[i] = avg_reward + exploration_bonus
        
        return np.argmax(ucb_values)


# ============================================================================
# PART 1.3: SIMULATION AND EVALUATION
# ============================================================================

class MABSimulation:
    """
    Simulation framework for running and evaluating MAB strategies.
    """
    
    def __init__(self, env: MABEnvironment):
        """
        Initialize simulation.
        
        Args:
            env (MABEnvironment): Environment instance
        """
        self.env = env
        self.results = {}
    
    def run_strategy(self, strategy: BanditStrategy, strategy_name: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Run a single strategy for 1000 iterations.
        
        Args:
            strategy (BanditStrategy): Bandit strategy instance
            strategy_name (str): Name of strategy for tracking
            
        Returns:
            Tuple[pd.DataFrame, Dict]: Updated dataset and strategy statistics
        """
        print(f"\n{'='*80}")
        print(f"Running Strategy: {strategy_name}")
        print(f"{'='*80}")
        
        # Reset seeds per strategy so every algorithm faces the same sequence of patients
        random.seed(self.env.group_id)
        np.random.seed(self.env.group_id)
        
        # Create copy of dataset for this strategy
        dataset = self.env.dataset.copy()
        strategy.reset()
        
        # Simulate 1000 patient treatments
        for patient_id in range(1000):
            # Select medicine based on strategy
            medicine_idx = strategy.select_arm()
            
            # Get clinical outcome (stochastic)
            clinical_outcome = self.env.get_clinical_outcome(medicine_idx)
            
            # Get patient severity
            severity = dataset.loc[patient_id, 'severity_score']
            
            # Calculate utility score
            utility_score = self.env.calculate_utility_score(clinical_outcome, severity)
            
            # Update dataset
            dataset.loc[patient_id, 'assigned_medicine'] = medicine_idx
            dataset.loc[patient_id, 'clinical_outcome'] = clinical_outcome
            dataset.loc[patient_id, 'utility_score'] = utility_score
            
            # Update strategy statistics passing both metrics
            strategy.update(medicine_idx, clinical_outcome, utility_score)
        
        # Print summary statistics
        self._print_strategy_summary(strategy, strategy_name, dataset)
        
        return dataset, strategy
    
    def _print_strategy_summary(self, strategy: BanditStrategy, name: str, dataset: pd.DataFrame):
        """
        Print comprehensive summary of strategy performance.
        
        Args:
            strategy (BanditStrategy): Completed strategy
            name (str): Strategy name
            dataset (pd.DataFrame): Resulting dataset
        """
        print(f"\nStrategy: {name}")
        print(f"Total Cumulative Reward: {strategy.cumulative_reward:.2f}")
        print(f"Total Patients Treated: {strategy.iteration}")
        print(f"Average Reward per Patient: {strategy.cumulative_reward / strategy.iteration:.4f}")
        
        print(f"\n{'Medicine':<12} {'Times Used':<15} {'Successes':<15} {'Avg Outcome Est':<15}")
        print("-" * 65)
        
        for i in range(self.env.num_medicines):
            times_used = int(strategy.arm_counts[i])
            successes = int(strategy.arm_successes[i])
            avg_reward = strategy.get_arm_average_reward(i)
            print(f"Medicine {i:<3} {times_used:<15} {successes:<15} {avg_reward:<15.4f}")
        
        # Identify best medicine (highest cumulative usage)
        best_medicine_idx = np.argmax(strategy.arm_counts)
        print(f"\nMost Prescribed Medicine: Medicine {best_medicine_idx}")
        print(f"True Best Medicine: Medicine {np.argmax(self.env.success_probabilities)}")
        
        recovery_rate = dataset['clinical_outcome'].sum() / len(dataset)
        print(f"Overall Recovery Rate: {recovery_rate:.2%}\n")


# ============================================================================
# PART 1.4: MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function for Part 1 - MAB Assignment.
    """
    
    # ========== TASK 1: Dataset Design ==========
    print("\n\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 20 + "PART 1: MULTI-ARMED BANDIT ASSIGNMENT" + " " * 20 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    env = MABEnvironment(group_id=146)
    env.display_configuration()
    
    # ========== TASK 2, 3, 4: Run Strategies ==========
    
    simulator = MABSimulation(env)
    
    # Task 2: Exploitation Strategy
    exploitation_strategy = ExploitationStrategy(num_arms=env.num_medicines)
    exploit_dataset, exploit_strat = simulator.run_strategy(
        exploitation_strategy, 
        "Exploitation Strategy (Greedy with Initial Testing)"
    )
    
    # Task 3: Epsilon-Greedy with different epsilon values
    eg_10_strategy = EpsilonGreedyStrategy(num_arms=env.num_medicines, epsilon=0.1)
    eg10_dataset, eg10_strat = simulator.run_strategy(
        eg_10_strategy,
        "Epsilon-Greedy Strategy (ε=0.10 - 10% Exploration)"
    )
    
    eg_01_strategy = EpsilonGreedyStrategy(num_arms=env.num_medicines, epsilon=0.01)
    eg01_dataset, eg01_strat = simulator.run_strategy(
        eg_01_strategy,
        "Epsilon-Greedy Strategy (ε=0.01 - 1% Exploration)"
    )
    
    eg_50_strategy = EpsilonGreedyStrategy(num_arms=env.num_medicines, epsilon=0.5)
    eg50_dataset, eg50_strat = simulator.run_strategy(
        eg_50_strategy,
        "Epsilon-Greedy Strategy (ε=0.50 - 50% Exploration)"
    )
    
    # Task 4: UCB1 Strategy
    ucb1_strategy = UCB1Strategy(num_arms=env.num_medicines)
    ucb_dataset, ucb_strat = simulator.run_strategy(
        ucb1_strategy,
        "UCB1 Strategy (Confidence-Based Selection)"
    )
    
    # ========== TASK 5: Comparative Analysis ==========
    
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 25 + "COMPARATIVE ANALYSIS" + " " * 33 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80 + "\n")
    
    # Collect all strategies for comparison
    strategies = {
        'Exploitation': exploit_strat,
        'ε-Greedy (10%)': eg10_strat,
        'ε-Greedy (1%)': eg01_strat,
        'ε-Greedy (50%)': eg50_strat,
        'UCB1': ucb_strat
    }
    
    # Generate comparison table
    comparison_data = []
    for name, strat in strategies.items():
        comparison_data.append({
            'Strategy': name,
            'Cumulative Reward': round(strat.cumulative_reward, 2),
            'Avg Reward/Patient': round(strat.cumulative_reward / 1000, 4),
            'Best Medicine Identified': np.argmax(strat.arm_counts),
            'True Best': np.argmax(env.success_probabilities)
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 100)
    print(comparison_df.to_string(index=False))
    print("=" * 100)
    
    # Answer the 4 analytical questions
    print("\n" + "="*80)
    print("ANALYTICAL QUESTIONS - ANSWERS")
    print("="*80)
    
    # Q1: Highest cumulative reward
    best_strategy = max(strategies.items(), key=lambda x: x[1].cumulative_reward)
    print(f"\n1. HIGHEST CUMULATIVE REWARD:")
    print(f"   Strategy: {best_strategy[0]}")
    print(f"   Cumulative Reward: {best_strategy[1].cumulative_reward:.2f}")
    
    # Q2: Fastest convergence (earliest identification of best medicine)
    print(f"\n2. FASTEST CONVERGENCE (Earliest Best Medicine Identification):")
    for name, strat in strategies.items():
        print(f"   {name}:")
        for i in range(100, 1001, 100):
            # Look only at the arms selected UP TO iteration i
            history_slice = strat.selection_history[:i]
            # Count occurrences of each arm in this slice
            counts = np.bincount(history_slice, minlength=env.num_medicines)
            most_prescribed = np.argmax(counts)
            print(f"      By iteration {i}, most prescribed = Medicine {most_prescribed}")
    
    # Q3: Most stable performance (least fluctuations)
    print(f"\n3. STABILITY ANALYSIS (Least Fluctuations):")
    for name, strat in strategies.items():
        # Use incremental per-step rewards to determine actual step-to-step variance
        step_rewards = np.array(strat.step_reward_history)
        
        batch_size = 100
        batch_avgs = []
        for i in range(0, 1000, batch_size):
            batch = step_rewards[i:i+batch_size]
            if len(batch) > 0:
                batch_avgs.append(np.mean(batch))
        
        stability = np.std(batch_avgs) if batch_avgs else 0
        print(f"   {name}: Stability Score (lower=more stable) = {stability:.4f}")
    
    # Q4: Recommendation for real-world
    print(f"\n4. RECOMMENDATION FOR REAL-WORLD HOSPITAL DEPLOYMENT:")
    print(f"   ✓ Recommended Strategy: UCB1 or ε-Greedy (10%)")
    print(f"   Justification:")
    print(f"   - UCB1 provides theoretically-optimal exploration-exploitation balance")
    print(f"   - ε-Greedy (10%) offers controlled clinical trial benefits")
    print(f"   - Both maintain patient safety while discovering better treatments")
    print(f"   - Pure exploitation risks missing superior treatments")
    print(f"   - High exploration (50%) wastes resources on clearly inferior medicines\n")
    
    # ========== VISUALIZATION ==========
    
    print("\nGenerating comparative visualization...")
    
    plt.figure(figsize=(14, 8))
    
    # Plot cumulative rewards for all strategies
    for name, strat in strategies.items():
        plt.plot(strat.reward_history, label=name, linewidth=2, alpha=0.8)
    
    plt.xlabel('Number of Patients', fontsize=12, fontweight='bold')
    plt.ylabel('Cumulative Reward', fontsize=12, fontweight='bold')
    plt.title('Cumulative Reward vs. Number of Patients\nComparative Analysis of MAB Strategies - Group 146', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig('mab_comparative_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Visualization saved as 'mab_comparative_analysis.png'")
    
    plt.show()
    
    # ========== SUMMARY ==========
    
    print("\n" + "="*80)
    print("PART 1 - MAB ASSIGNMENT COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"✓ Dataset created with 1000 patients")
    print(f"✓ 4 strategies implemented and evaluated")
    print(f"✓ Comprehensive comparison and analysis completed")
    print(f"✓ Visualization generated")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
