import pandas as pd
from sklearn.metrics import cohen_kappa_score
from scipy.stats import chi2_contingency

# 1. Load the combined data
print("Loading data...")
df = pd.read_csv("FINAL_combined_sentiment_results.csv")

# 2. Extract the Time Period from the source_file name
def get_time_period(filename):
    filename = str(filename).lower()
    if 'pretrump' in filename:
        return 'Pre-Trump'
    elif 'precovid' in filename:
        return 'Pre-Covid'
    elif 'postcovid' in filename:
        return 'Post-Covid'
    elif 'covid' in filename:
        return 'Covid'
    else:
        return 'Other'

df['Time_Period'] = df['source_file'].apply(get_time_period)

# Drop empty rows (NaNs) and ignore any rows where the models threw an error
df = df.dropna(subset=['model_A_label', 'model_B_label'])
df = df[(df['model_A_label'] != 'Error') & (df['model_B_label'] != 'Error')]

# 3. Analyze each time period
time_periods = ['Pre-Trump', 'Pre-Covid', 'Covid', 'Post-Covid']

# We will save the tables to an Excel file for easy sharing
writer = pd.ExcelWriter('Model_Overlap_By_Period.xlsx', engine='openpyxl')

for period in time_periods:
    print(f"\n{'='*40}")
    print(f"TIME PERIOD: {period.upper()}")
    print(f"{'='*40}")
    
    # Filter data for this specific period
    period_df = df[df['Time_Period'] == period]
    
    if period_df.empty:
        print("No data found for this period.")
        continue
        
    # Create the Overlap Table (Cross-tabulation)
    # Model A is rows, Model B is columns
    overlap_table = pd.crosstab(
        period_df['model_A_label'], 
        period_df['model_B_label'], 
        margins=True, 
        margins_name="Total"
    )
    
    print("\nPrediction Overlap Table (Model A vs Model B):")
    print(overlap_table)
    
    # Save this table to its own sheet in the Excel file
    overlap_table.to_excel(writer, sheet_name=period)
    
    # -- HYPOTHESIS TESTS --
    
    # Test 1: Cohen's Kappa (Measures inter-rater agreement)
    # 1.0 is perfect agreement, 0.0 is random chance
    kappa = cohen_kappa_score(period_df['model_A_label'], period_df['model_B_label'])
    
    # Test 2: Chi-Square Test of Independence
    # Tests if the distribution of predictions are significantly related
    contingency_table = pd.crosstab(period_df['model_A_label'], period_df['model_B_label'])
    chi2, p_val, dof, expected = chi2_contingency(contingency_table)
    
    print("\n--- Statistical Tests ---")
    print(f"Cohen's Kappa Score: {kappa:.4f}")
    if kappa > 0.8:
        print(" -> Interpretation: Almost Perfect Agreement")
    elif kappa > 0.6:
        print(" -> Interpretation: Substantial Agreement")
    elif kappa > 0.4:
        print(" -> Interpretation: Moderate Agreement")
    elif kappa > 0.2:
        print(" -> Interpretation: Fair Agreement")
    else:
        print(" -> Interpretation: Slight or Poor Agreement")
        
    print(f"Chi-Square p-value: {p_val:.4e}")
    if p_val < 0.05:
        print(" -> Interpretation: The models' predictions are significantly related (Reject Null Hypothesis of independence).")
    else:
        print(" -> Interpretation: No significant relationship found between the models' predictions.")

writer.close()
print("\nSuccess! All tables have been saved to 'Model_Overlap_By_Period.xlsx' so you can share them with Geoffrey and the team.")