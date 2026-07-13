import pandas as pd
import numpy as np
import scipy.stats as stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 0. Load and Prep the Data
# ---------------------------------------------------------
print("Loading data...")
df = pd.read_csv("FINAL_combined_sentiment_results.csv", low_memory=False)

df = df.dropna(subset=['model_A_label (Twitter Roberta)', 'model_B_label(General Roberta)'])
df = df[(df['model_A_label (Twitter Roberta)'] != 'Error') & (df['model_B_label(General Roberta)'] != 'Error')]

# FIXED: Check for 'postcovid' BEFORE 'covid' so they don't overlap!
def get_time_period(filename):
    filename = str(filename).lower()
    if 'pretrump' in filename: return 'Pre-Trump'
    if 'precovid' in filename: return 'Pre-Covid'
    if 'postcovid' in filename: return 'Post-Covid'
    if 'covid' in filename: return 'Covid'
    return 'Unknown'

df['Time_Period'] = df['source_file'].apply(get_time_period)

time_order = ['Pre-Trump', 'Pre-Covid', 'Covid', 'Post-Covid']
df = df[df['Time_Period'].isin(time_order)]

# Convert text labels to ordinal numeric categories (1, 2, 3)
sentiment_mapping = {'Negative': 1, 'Neutral': 2, 'Positive': 3}
df['Model_A_Numeric'] = df['model_A_label (Twitter Roberta)'].map(sentiment_mapping)
df['Model_B_Numeric'] = df['model_B_label(General Roberta)'].map(sentiment_mapping)

# ---------------------------------------------------------
# Define the Statistical Test Function
# ---------------------------------------------------------
def run_tests_for_model(model_col_name, model_display_name):
    print(f"\n{'='*50}")
    print(f"ANALYSIS FOR {model_display_name}")
    print(f"{'='*50}")

    # Group data by time period
    groups = [df[df['Time_Period'] == period][model_col_name].dropna() for period in time_order]

    # 1. Kruskal-Wallis Test
    kw_stat, kw_p = stats.kruskal(*groups)
    print(f"1) Kruskal-Wallis Test:")
    print(f"   H-statistic: {kw_stat:.4f}, p-value: {kw_p:.4e}")
    if kw_p < 0.05:
        print("   -> Significant: Sentiment distribution differs across time periods.")
    else:
        print("   -> Not Significant: No detectable difference across time periods.")

    # 2. Kendall's Tau-b Test (Replaces Jonckheere-Terpstra for Monotonic Trend)
    # We create a numeric mapping for time periods to calculate the correlation
    time_numeric_mapping = {'Pre-Trump': 1, 'Pre-Covid': 2, 'Covid': 3, 'Post-Covid': 4}
    df['Time_Numeric'] = df['Time_Period'].map(time_numeric_mapping)
    
    # Calculate Kendall's Tau on the whole column
    tau_stat, tau_p = stats.kendalltau(df['Time_Numeric'], df[model_col_name])
    print(f"\n2) Kendall's Tau-b Test (Monotonic Trend):")
    print(f"   Statistic: {tau_stat:.4f}, p-value: {tau_p:.4e}")
    if tau_p < 0.05:
        print("   -> Significant: There is a monotonic trend in sentiment over time.")
    else:
        print("   -> Not Significant: The changes over time are NOT strictly monotonic (they fluctuate).")

    # 3. Dunn's Test with Bonferroni Correction (Only if KW is significant)
    if kw_p < 0.05:
        print(f"\n3) Dunn's Test with Bonferroni Correction (p-values):")
        dunn_df = df[['Time_Period', model_col_name]].dropna()
        p_values = sp.posthoc_dunn(dunn_df, val_col=model_col_name, group_col='Time_Period', p_adjust='bonferroni')
        p_values = p_values.reindex(index=time_order, columns=time_order)
        print(p_values.round(4))
        print("\n   (Values < 0.05 indicate a significant difference between those two specific periods)")
    else:
        print(f"\n3) Dunn's Test skipped (Kruskal-Wallis was not significant).")

# Run tests for both models
run_tests_for_model('Model_A_Numeric', 'MODEL A (Twitter RoBERTa)')
run_tests_for_model('Model_B_Numeric', 'MODEL B (General RoBERTa)')

# ---------------------------------------------------------
# 4. Visualize the Proportions
# ---------------------------------------------------------
print("\nGenerating proportion visualizations...")
"""
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def plot_proportions(ax, model_label_col, title):
    counts = df.groupby(['Time_Period', model_label_col]).size().unstack(fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0)
    proportions = proportions.reindex(time_order)
    
    # Colors: Red=Negative, Grey=Neutral, Blue=Positive
    proportions.plot(kind='bar', stacked=True, ax=ax, color=['#e63946', '#a8dadc', '#1d3557'], edgecolor='black')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Time Period', fontsize=12)
    ax.set_ylabel('Proportion of Posts', fontsize=12)
    ax.tick_params(axis='x', rotation=0)
    
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, ['Negative', 'Neutral', 'Positive'], title='Sentiment', loc='center left', bbox_to_anchor=(1, 0.5))

plot_proportions(axes[0], 'model_A_label', 'Model A Proportions by Time Period')
plot_proportions(axes[1], 'model_B_label', 'Model B Proportions by Time Period')

plt.tight_layout()
plt.savefig('Sentiment_Proportions_Over_Time.png', dpi=300)
print("Visualization saved as 'Sentiment_Proportions_Over_Time.png'.")
"""
sentiment_colors = {
    'Negative': '#e63946', # Red
    'Neutral': '#a8dadc',  # Light blue/Grey
    'Positive': '#1d3557'  # Dark blue
}

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

def plot_proportions(ax, model_label_col, title):
    # Calculate proportions and handle missing time periods
    counts = df.groupby(['Time_Period', model_label_col]).size().unstack(fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0)
    proportions = proportions.reindex(time_order)
    
    # 1. FIX COLORS: Get the present sentiments and their mapped colors
    present_sentiments = proportions.columns.tolist()
    # Create a dynamic color list based on present sentiments
    bar_colors = [sentiment_colors[s] for s in present_sentiments]
    
    # Plot as stacked bars with the dynamic color list
    proportions.plot(kind='bar', stacked=True, ax=ax, color=bar_colors, edgecolor='black')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Time Period', fontsize=12)
    ax.set_ylabel('Proportion of Posts', fontsize=12)
    ax.tick_params(axis='x', rotation=0)
    
    # 2. FIX LEGEND: Generate legend dynamically from the actual column names
    handles, labels = ax.get_legend_handles_labels()
    # We use the 'labels' list, which is proportions.columns, and not a hardcoded list.
    ax.legend(handles, labels, title='Sentiment', loc='center left', bbox_to_anchor=(1, 0.5))

# Plot both models
plot_proportions(axes[0], 'model_A_label (Twitter Roberta)', 'Model A Proportions by Time Period')
plot_proportions(axes[1], 'model_B_label(General Roberta)', 'Model B Proportions by Time Period')

plt.tight_layout()
plt.savefig('Sentiment_Proportions_Over_Time.png', dpi=300)
print("Visualization saved as 'Sentiment_Proportions_Over_Time_2.png'.")