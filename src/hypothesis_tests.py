import pandas as pd
import numpy as np
from scipy import stats

def run_categorical_risk_test(df, feature_column):
    """
    Modular function to run a Chi-Squared test on Claim Frequency (Risk) across categories.
    Applies to: Province, PostalCode, and Gender.
    """
    print(f"\n" + "="*65)
    print(f"📊 MODULAR CHI-SQUARE TEST: {feature_column} vs Claim Frequency")
    print("="*65)
    
    # 1. Create a local copy to safeguard the root dataframe
    df_local = df.copy()
    
    # 2. Build explicit binary 'HasClaim' tracking column if not present
    if 'HasClaim' not in df_local.columns:
        df_local['HasClaim'] = (pd.to_numeric(df_local['TotalClaims'], errors='coerce').fillna(0) > 0).astype(int)
    else:
        df_local['HasClaim'] = pd.to_numeric(df_local['HasClaim'], errors='coerce').fillna(0).astype(int)
        
    if feature_column not in df_local.columns:
        print(f"❌ Error: Column '{feature_column}' is missing from the dataset.")
        return None, None

    # 3. Formulate the contingency table (Frequency Counts)
    contingency_table = pd.crosstab(df_local[feature_column], df_local['HasClaim'])
    print(f"\nDistribution Sample (Top 5 Classes):")
    print(contingency_table.head(5))
    
    # 4. Perform Pearson's Chi-Squared Test
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(contingency_table)
    
    # 5. Output beautiful metrics report
    print(f"\nChi-Square Statistic : {chi2_stat:.4f}")
    print(f"Calculated p-value   : {p_value:.6f}")
    
    if p_value < 0.05:
        print(f"📢 Decision: REJECT H0 (p < 0.05)")
        print(f"Result  : There is a statistically significant risk difference across '{feature_column}'.")
    else:
        print(f"📢 Decision: FAIL TO REJECT H0 (p >= 0.05)")
        print(f"Result  : No statistically significant risk difference detected across '{feature_column}'.")
    print("="*65 + "\n")
    
    return p_value, chi2_stat


def run_numerical_margin_test(df, feature_column, group_a, group_b):
    """
    Modular function to run a Two-Sample T-Test comparing the numerical average Margins.
    Applies to: PostalCode (Group A vs Group B).
    """
    print(f"\n" + "="*65)
    print(f"📊 MODULAR TWO-SAMPLE T-TEST: Margin Performance ({group_a} vs {group_b})")
    print("="*65)
    
    df_local = df.copy()
    
    # 1. Generate Margin variable if not present (Margin = Premium - Claims)
    if 'Margin' not in df_local.columns:
        df_local['Margin'] = df_local['TotalPremium'] - df_local['TotalClaims']
        
    # 2. Extract specific segmentations
    sample_a = df_local[df_local[feature_column] == group_a]['Margin'].dropna()
    sample_b = df_local[df_local[feature_column] == group_b]['Margin'].dropna()
    
    if len(sample_a) == 0 or len(sample_b) == 0:
        print(f"❌ Error: One or both comparison groups ({group_a} or {group_b}) contain zero records.")
        return None, None
        
    print(f"Group A ({group_a}) Mean Margin: {sample_a.mean():.2f} (n={len(sample_a)})")
    print(f"Group B ({group_b}) Mean Margin: {sample_b.mean():.2f} (n={len(sample_b)})")
    
    # 3. Run Welch's T-Test (equal_var=False handles unbalanced group populations perfectly)
    t_stat, p_value = stats.ttest_ind(sample_a, sample_b, equal_var=False)
    
    # 4. Output metrics report
    print(f"\nT-Statistic        : {t_stat:.4f}")
    print(f"Calculated p-value : {p_value:.6f}")
    
    if p_value < 0.05:
        print(f"📢 Decision: REJECT H0 (p < 0.05)")
        print(f"Result  : There is a statistically significant profit margin difference between these zip codes.")
    else:
        print(f"📢 Decision: FAIL TO REJECT H0 (p >= 0.05)")
        print(f"Result  : The profit margin difference is purely random variation.")
    print("="*65 + "\n")
    
    return p_value, t_stat