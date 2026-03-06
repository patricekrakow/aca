import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, ks_2samp, ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns

class CanaryStatisticalTests:
    """Apply various statistical tests to canary analysis data."""
    
    def __init__(self, baseline, canary, alpha=0.05):
        """
        Initialize with baseline and canary data.
        
        Args:
            baseline: Array of baseline metric values
            canary: Array of canary metric values
            alpha: Significance level (default 0.05)
        """
        self.baseline = np.array(baseline)
        self.canary = np.array(canary)
        self.alpha = alpha
        
    def students_t_test(self, equal_var=False):
        """
        Perform Student's t-test (parametric).
        Good for: Normally distributed data, comparing means.
        """
        statistic, pvalue = ttest_ind(self.baseline, self.canary, equal_var=equal_var)
        
        return {
            'test_name': "Student's t-test (Welch)" if not equal_var else "Student's t-test",
            'statistic': statistic,
            'p_value': pvalue,
            'reject_null': pvalue < self.alpha,
            'interpretation': f"{'Reject' if pvalue < self.alpha else 'Fail to reject'} null hypothesis at α={self.alpha}",
            'mean_diff': np.mean(self.canary) - np.mean(self.baseline),
            'mean_diff_pct': ((np.mean(self.canary) - np.mean(self.baseline)) / np.mean(self.baseline)) * 100
        }
    
    def mann_whitney_u_test(self):
        """
        Perform Mann-Whitney U test (non-parametric).
        Good for: Non-normal data, comparing distributions, robust to outliers.
        """
        statistic, pvalue = mannwhitneyu(self.baseline, self.canary, alternative='two-sided')
        
        return {
            'test_name': 'Mann-Whitney U test',
            'statistic': statistic,
            'p_value': pvalue,
            'reject_null': pvalue < self.alpha,
            'interpretation': f"{'Reject' if pvalue < self.alpha else 'Fail to reject'} null hypothesis at α={self.alpha}",
            'median_diff': np.median(self.canary) - np.median(self.baseline),
            'median_diff_pct': ((np.median(self.canary) - np.median(self.baseline)) / np.median(self.baseline)) * 100
        }
    
    def kolmogorov_smirnov_test(self):
        """
        Perform Kolmogorov-Smirnov test (non-parametric).
        Good for: Detecting any distributional difference, sensitive to shape changes.
        """
        statistic, pvalue = ks_2samp(self.baseline, self.canary)
        
        return {
            'test_name': 'Kolmogorov-Smirnov test',
            'statistic': statistic,
            'p_value': pvalue,
            'reject_null': pvalue < self.alpha,
            'interpretation': f"{'Reject' if pvalue < self.alpha else 'Fail to reject'} null hypothesis at α={self.alpha}"
        }
    
    def permutation_test(self, n_permutations=10000):
        """
        Perform permutation test (non-parametric).
        Good for: Any metric, no distributional assumptions, exact p-values for small samples.
        """
        # Observed difference in means
        observed_diff = np.mean(self.canary) - np.mean(self.baseline)
        
        # Combine datasets
        combined = np.concatenate([self.baseline, self.canary])
        n_baseline = len(self.baseline)
        
        # Permutation test
        perm_diffs = []
        for _ in range(n_permutations):
            np.random.shuffle(combined)
            perm_baseline = combined[:n_baseline]
            perm_canary = combined[n_baseline:]
            perm_diffs.append(np.mean(perm_canary) - np.mean(perm_baseline))
        
        # Calculate p-value (two-tailed)
        pvalue = np.mean(np.abs(perm_diffs) >= np.abs(observed_diff))
        
        return {
            'test_name': f'Permutation test ({n_permutations} permutations)',
            'statistic': observed_diff,
            'p_value': pvalue,
            'reject_null': pvalue < self.alpha,
            'interpretation': f"{'Reject' if pvalue < self.alpha else 'Fail to reject'} null hypothesis at α={self.alpha}",
            'mean_diff': observed_diff
        }
    
    def effect_size_cohens_d(self):
        """
        Calculate Cohen's d effect size.
        Interpretation: 0.2 = small, 0.5 = medium, 0.8 = large
        """
        mean_diff = np.mean(self.canary) - np.mean(self.baseline)
        pooled_std = np.sqrt((np.var(self.baseline) + np.var(self.canary)) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        if abs(cohens_d) < 0.2:
            magnitude = "negligible"
        elif abs(cohens_d) < 0.5:
            magnitude = "small"
        elif abs(cohens_d) < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"
        
        return {
            'cohens_d': cohens_d,
            'magnitude': magnitude,
            'interpretation': f"Effect size is {magnitude} (Cohen's d = {cohens_d:.3f})"
        }
    
    def run_all_tests(self):
        """Run all statistical tests and return results."""
        results = {
            't_test': self.students_t_test(),
            'mann_whitney': self.mann_whitney_u_test(),
            'ks_test': self.kolmogorov_smirnov_test(),
            'permutation': self.permutation_test(),
            'effect_size': self.effect_size_cohens_d()
        }
        return results
    
    def print_summary(self):
        """Print a summary of all test results."""
        results = self.run_all_tests()
        
        print("=" * 80)
        print("CANARY ANALYSIS - STATISTICAL TEST SUMMARY")
        print("=" * 80)
        print(f"\nBaseline: n={len(self.baseline)}, mean={np.mean(self.baseline):.2f}, median={np.median(self.baseline):.2f}, std={np.std(self.baseline):.2f}")
        print(f"Canary:   n={len(self.canary)}, mean={np.mean(self.canary):.2f}, median={np.median(self.canary):.2f}, std={np.std(self.canary):.2f}")
        
        print("\n" + "-" * 80)
        print("TEST RESULTS")
        print("-" * 80)
        
        for test_name, result in results.items():
            if test_name == 'effect_size':
                print(f"\nEffect Size (Cohen's d):")
                print(f"  {result['interpretation']}")
            else:
                print(f"\n{result['test_name']}:")
                print(f"  p-value: {result['p_value']:.6f}")
                print(f"  Decision: {result['interpretation']}")
                if 'mean_diff_pct' in result:
                    print(f"  Mean difference: {result['mean_diff_pct']:.2f}%")
                elif 'median_diff_pct' in result:
                    print(f"  Median difference: {result['median_diff_pct']:.2f}%")
        
        print("\n" + "=" * 80)
        
        # Recommendation
        print("\nRECOMMENDATION:")
        significant_tests = sum(1 for k, v in results.items() 
                               if k != 'effect_size' and v['reject_null'])
        total_tests = len(results) - 1  # Exclude effect_size
        
        if significant_tests >= 3:
            print("  ⚠️  STRONG EVIDENCE of difference - Consider blocking canary deployment")
        elif significant_tests >= 2:
            print("  ⚠️  MODERATE EVIDENCE of difference - Investigate further")
        elif significant_tests == 1:
            print("  ⚡ WEAK EVIDENCE of difference - Monitor closely")
        else:
            print("  ✅ NO SIGNIFICANT DIFFERENCE detected - Canary looks good")
        
        return results


def visualize_comparison(baseline, canary, metric_name="Metric"):
    """Create comprehensive visualization comparing baseline and canary."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Canary Analysis: {metric_name}', fontsize=16)
    
    # Time series
    ax = axes[0, 0]
    ax.plot(baseline, label='Baseline', alpha=0.7, linewidth=1)
    ax.plot(canary, label='Canary', alpha=0.7, linewidth=1)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Value')
    ax.set_title('Time Series Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Histograms
    ax = axes[0, 1]
    ax.hist(baseline, bins=30, alpha=0.5, label='Baseline', density=True)
    ax.hist(canary, bins=30, alpha=0.5, label='Canary', density=True)
    ax.axvline(np.mean(baseline), color='blue', linestyle='--', alpha=0.7, label='Baseline mean')
    ax.axvline(np.mean(canary), color='orange', linestyle='--', alpha=0.7, label='Canary mean')
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
    ax.set_title('Distribution Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Box plot
    ax = axes[1, 0]
    ax.boxplot([baseline, canary], labels=['Baseline', 'Canary'])
    ax.set_ylabel('Value')
    ax.set_title('Box Plot Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Q-Q plot
    ax = axes[1, 1]
    percentiles = np.linspace(0, 100, 100)
    baseline_quantiles = np.percentile(baseline, percentiles)
    canary_quantiles = np.percentile(canary, percentiles)
    ax.scatter(baseline_quantiles, canary_quantiles, alpha=0.5)
    min_val = min(baseline_quantiles.min(), canary_quantiles.min())
    max_val = max(baseline_quantiles.max(), canary_quantiles.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='y=x (identical distributions)')
    ax.set_xlabel('Baseline Quantiles')
    ax.set_ylabel('Canary Quantiles')
    ax.set_title('Q-Q Plot')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# Example: Test on generated data
if __name__ == '__main__':
    # Test on different scenarios
    scenarios_to_test = [
        ('no_change', 'latency'),
        ('latency_regression', 'latency'),
        ('error_spike', 'error_rate'),
        ('subtle_degradation', 'latency')
    ]
    
    for scenario, metric in scenarios_to_test:
        print("\n\n")
        print("*" * 80)
        print(f"TESTING SCENARIO: {scenario.upper()} - Metric: {metric}")
        print("*" * 80)
        
        # Load data
        df = pd.read_csv(f'/mnt/user-data/outputs/canary_{scenario}_{metric}.csv')
        
        # Run tests
        tester = CanaryStatisticalTests(df['baseline'], df['canary'], alpha=0.05)
        results = tester.print_summary()
        
        # Create visualization
        fig = visualize_comparison(df['baseline'].values, df['canary'].values, 
                                   f"{scenario.replace('_', ' ').title()} - {metric}")
        fig.savefig(f'/mnt/user-data/outputs/statistical_analysis_{scenario}_{metric}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close(fig)
        
    print("\n\n✓ Statistical analysis complete! Visualizations saved.")
