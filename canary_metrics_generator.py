import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class CanaryMetricsGenerator:
    """Generate synthetic metric time series for canary analysis testing."""
    
    def __init__(self, n_points=1000, sampling_interval_seconds=60):
        """
        Initialize the generator.
        
        Args:
            n_points: Number of data points to generate
            sampling_interval_seconds: Time between samples in seconds
        """
        self.n_points = n_points
        self.sampling_interval = sampling_interval_seconds
        self.timestamps = self._generate_timestamps()
        
    def _generate_timestamps(self):
        """Generate realistic timestamps."""
        start_time = datetime.now() - timedelta(seconds=self.n_points * self.sampling_interval)
        return [start_time + timedelta(seconds=i * self.sampling_interval) 
                for i in range(self.n_points)]
    
    def generate_request_rate(self, baseline_rate=1000, canary_multiplier=1.0, 
                             noise_level=0.1, add_trend=False, add_seasonality=False):
        """
        Generate request rate metrics (count-based, Poisson-like).
        
        Args:
            baseline_rate: Average requests per sampling interval
            canary_multiplier: Multiplier for canary (1.0 = no change, 1.1 = 10% increase)
            noise_level: Amount of random variation (0.1 = 10% std dev)
            add_trend: Add linear trend over time
            add_seasonality: Add periodic pattern (simulates daily cycles)
        """
        baseline = np.random.poisson(baseline_rate, self.n_points)
        
        # Add noise
        baseline = baseline * (1 + np.random.normal(0, noise_level, self.n_points))
        
        # Add trend if requested
        if add_trend:
            trend = np.linspace(0, baseline_rate * 0.2, self.n_points)
            baseline += trend
            
        # Add seasonality if requested
        if add_seasonality:
            seasonality = baseline_rate * 0.3 * np.sin(2 * np.pi * np.arange(self.n_points) / 100)
            baseline += seasonality
        
        # Generate canary with multiplier
        canary = baseline * canary_multiplier
        
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'baseline': np.maximum(0, baseline),  # Ensure non-negative
            'canary': np.maximum(0, canary)
        })
    
    def generate_latency(self, baseline_p50=100, baseline_p99=500, 
                        canary_p50_multiplier=1.0, canary_p99_multiplier=1.0,
                        distribution='lognormal'):
        """
        Generate latency metrics (in milliseconds, log-normal distributed).
        
        Args:
            baseline_p50: Median latency for baseline
            baseline_p99: 99th percentile latency for baseline
            canary_p50_multiplier: Multiplier for canary p50
            canary_p99_multiplier: Multiplier for canary p99
            distribution: 'lognormal' or 'gamma'
        """
        if distribution == 'lognormal':
            # Calculate lognormal parameters from percentiles
            # For lognormal: p50 = exp(mu), p99 = exp(mu + 2.33*sigma)
            mu_baseline = np.log(baseline_p50)
            sigma_baseline = (np.log(baseline_p99) - mu_baseline) / 2.33
            
            baseline = np.random.lognormal(mu_baseline, sigma_baseline, self.n_points)
            
            mu_canary = np.log(baseline_p50 * canary_p50_multiplier)
            sigma_canary = (np.log(baseline_p99 * canary_p99_multiplier) - mu_canary) / 2.33
            
            canary = np.random.lognormal(mu_canary, sigma_canary, self.n_points)
        else:  # gamma
            # Approximate gamma parameters
            shape_baseline = 2
            scale_baseline = baseline_p50 / shape_baseline
            
            baseline = np.random.gamma(shape_baseline, scale_baseline, self.n_points)
            
            scale_canary = (baseline_p50 * canary_p50_multiplier) / shape_baseline
            canary = np.random.gamma(shape_baseline, scale_canary, self.n_points)
        
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'baseline': baseline,
            'canary': canary
        })
    
    def generate_error_rate(self, baseline_error_rate=0.01, canary_error_rate=0.01,
                           request_count=1000):
        """
        Generate error rate metrics (proportion-based, binomial).
        
        Args:
            baseline_error_rate: Error rate for baseline (0.01 = 1%)
            canary_error_rate: Error rate for canary
            request_count: Number of requests per sample (for binomial)
        """
        baseline_errors = np.random.binomial(request_count, baseline_error_rate, self.n_points)
        canary_errors = np.random.binomial(request_count, canary_error_rate, self.n_points)
        
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'baseline': baseline_errors / request_count,  # As proportion
            'canary': canary_errors / request_count
        })
    
    def generate_cpu_utilization(self, baseline_mean=60, canary_mean=60,
                                baseline_std=10, canary_std=10):
        """
        Generate CPU utilization metrics (bounded 0-100%, normal-ish).
        
        Args:
            baseline_mean: Mean CPU % for baseline
            canary_mean: Mean CPU % for canary
            baseline_std: Standard deviation for baseline
            canary_std: Standard deviation for canary
        """
        baseline = np.random.normal(baseline_mean, baseline_std, self.n_points)
        canary = np.random.normal(canary_mean, canary_std, self.n_points)
        
        # Clip to valid range
        baseline = np.clip(baseline, 0, 100)
        canary = np.clip(canary, 0, 100)
        
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'baseline': baseline,
            'canary': canary
        })
    
    def generate_scenario(self, scenario_type='no_change'):
        """
        Generate a complete scenario with multiple metrics.
        
        Scenario types:
        - 'no_change': Canary identical to baseline (null hypothesis)
        - 'latency_regression': Canary has higher latency
        - 'error_spike': Canary has more errors
        - 'performance_improvement': Canary is better
        - 'subtle_degradation': Small but consistent degradation
        """
        scenarios = {
            'no_change': {
                'request_rate': (1000, 1.0),
                'latency_p50': (100, 1.0),
                'latency_p99': (500, 1.0),
                'error_rate': (0.01, 0.01),
                'cpu': (60, 60)
            },
            'latency_regression': {
                'request_rate': (1000, 1.0),
                'latency_p50': (100, 1.15),  # 15% slower
                'latency_p99': (500, 1.25),  # 25% slower at p99
                'error_rate': (0.01, 0.01),
                'cpu': (60, 65)
            },
            'error_spike': {
                'request_rate': (1000, 1.0),
                'latency_p50': (100, 1.0),
                'latency_p99': (500, 1.0),
                'error_rate': (0.01, 0.03),  # 3x error rate
                'cpu': (60, 60)
            },
            'performance_improvement': {
                'request_rate': (1000, 1.0),
                'latency_p50': (100, 0.85),  # 15% faster
                'latency_p99': (500, 0.90),  # 10% faster
                'error_rate': (0.01, 0.005),  # Fewer errors
                'cpu': (60, 55)
            },
            'subtle_degradation': {
                'request_rate': (1000, 1.0),
                'latency_p50': (100, 1.03),  # 3% slower (subtle)
                'latency_p99': (500, 1.05),
                'error_rate': (0.01, 0.012),  # 20% more errors
                'cpu': (60, 62)
            }
        }
        
        params = scenarios.get(scenario_type, scenarios['no_change'])
        
        # Generate all metrics
        req_rate = self.generate_request_rate(
            baseline_rate=params['request_rate'][0],
            canary_multiplier=params['request_rate'][1],
            add_seasonality=True
        )
        
        latency = self.generate_latency(
            baseline_p50=params['latency_p50'][0],
            canary_p50_multiplier=params['latency_p50'][1],
            baseline_p99=params['latency_p99'][0],
            canary_p99_multiplier=params['latency_p99'][1]
        )
        
        errors = self.generate_error_rate(
            baseline_error_rate=params['error_rate'][0],
            canary_error_rate=params['error_rate'][1]
        )
        
        cpu = self.generate_cpu_utilization(
            baseline_mean=params['cpu'][0],
            canary_mean=params['cpu'][1]
        )
        
        return {
            'request_rate': req_rate,
            'latency': latency,
            'error_rate': errors,
            'cpu_utilization': cpu
        }


def visualize_scenario(scenario_data, scenario_name='Canary Analysis'):
    """Create visualization of all metrics in a scenario."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(scenario_name, fontsize=16)
    
    metrics = [
        ('request_rate', 'Request Rate (req/min)', axes[0, 0]),
        ('latency', 'Latency (ms)', axes[0, 1]),
        ('error_rate', 'Error Rate', axes[1, 0]),
        ('cpu_utilization', 'CPU Utilization (%)', axes[1, 1])
    ]
    
    for metric_name, ylabel, ax in metrics:
        data = scenario_data[metric_name]
        ax.plot(data['timestamp'], data['baseline'], label='Baseline', alpha=0.7)
        ax.plot(data['timestamp'], data['canary'], label='Canary', alpha=0.7)
        ax.set_xlabel('Time')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# Example usage
if __name__ == '__main__':
    # Create generator
    gen = CanaryMetricsGenerator(n_points=500, sampling_interval_seconds=60)
    
    # Generate different scenarios
    scenarios = ['no_change', 'latency_regression', 'error_spike', 
                 'performance_improvement', 'subtle_degradation']
    
    for scenario in scenarios:
        print(f"\nGenerating scenario: {scenario}")
        data = gen.generate_scenario(scenario)
        
        # Save to CSV
        for metric_name, df in data.items():
            filename = f'/mnt/user-data/outputs/canary_{scenario}_{metric_name}.csv'
            df.to_csv(filename, index=False)
            print(f"  Saved {filename}")
        
        # Create visualization
        fig = visualize_scenario(data, f'Canary Analysis: {scenario.replace("_", " ").title()}')
        fig.savefig(f'/mnt/user-data/outputs/canary_{scenario}_visualization.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved visualization")
    
    print("\n✓ All scenarios generated successfully!")
    print("\nYou can now use these datasets to test statistical methods like:")
    print("  - T-tests (parametric)")
    print("  - Mann-Whitney U test (non-parametric)")
    print("  - Kolmogorov-Smirnov test")
    print("  - Permutation tests")
    print("  - Bayesian approaches")
