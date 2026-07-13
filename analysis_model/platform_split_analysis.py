import pandas as pd
import numpy as np
import scipy.stats as stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading data...")
# Load the combined data
df = pd.read_csv("FINAL_combined_sentiment_results.csv", low_memory=False)

# 1. Define Column Names 
model_a_col = 'model_A_label (Twitter Roberta)'
model_b_col = 'model_B_label(General Roberta)'
manual_col = 'MANUAL_CODE'
source_col = 'source_file'

# 2. Clean the Manual Coding Column
# We only want to keep 'Negative', 'Neutral', and 'Positive' (dropping '[Deleted]', etc.)
valid_sentiments = ['Negative', 'Neutral', 'Positive']
df[manual_col] = df[manual_col].astype(str).str.strip().str.capitalize()
df.loc[~df[manual_col].isin(valid_sentiments), manual_col] = np.nan

# 3. Define the Time Periods chronologically
def get_time_period(filename):
    filename = str(filename).lower()
    if 'pretrump' in filename: return 'Pre-Trump'
    if 'precovid' in filename: return 'Pre-Covid'
    if 'postcovid' in filename: return 'Post-Covid'
    if 'covid' in filename: return 'Covid'
    return 'Unknown'

df['Time_Period'] = df[source_col].apply(get_time_period)
time_order = ['Pre-Trump', 'Pre-Covid', 'Covid', 'Post-Covid']
df = df[df['Time_Period'].isin(time_order)]

# 4. Convert text labels to ordinal numbers (1, 2, 3) for the statistical tests
sentiment_mapping = {'Negative': 1, 'Neutral': 2, 'Positive': 3}
df['Model_A_Num'] = df[model_a_col].map(sentiment_mapping)
df['Model_B_Num'] = df[model_b_col].map(sentiment_mapping)
df['Manual_Num']  = df[manual_col].map(sentiment_mapping)

time_numeric_mapping = {'Pre-Trump': 1, 'Pre-Covid': 2, 'Covid': 3, 'Post-Covid': 4}
df['Time_Numeric'] = df['Time_Period'].map(time_numeric_mapping)

# 5. SPLIT THE DATASET
reddit_df = df[df[source_col].str.lower().str.contains('reddit')].copy()
twitter_df = df[df[source_col].str.lower().str.contains('x_data|twitter')].copy()

# ---------------------------------------------------------
# Define the Statistical Test Function
# ---------------------------------------------------------
def run_tests(data, col_num, title):
    print(f"\n{'-'*55}")
    print(f"{title}")
    print(f"{'-'*55}")

    # Group data by time period
    groups = [data[data['Time_Period'] == period][col_num].dropna() for period in time_order]
    
    # Check if we have enough data (just in case)
    if any(len(g) == 0 for g in groups):
        print(" -> Insufficient data across all time periods to run tests.")
        return

    # 1. Kruskal-Wallis Test
    kw_stat, kw_p = stats.kruskal(*groups)
    print(f"1) Kruskal-Wallis Test: p-value = {kw_p:.4e}")
    if kw_p < 0.05:
        print("   * Significant: Sentiment differs across time periods.")
    else:
        print("   * Not Significant: No detectable difference across time periods.")

    # 2. Kendall's Tau-b Test (Trend)
    valid_data = data.dropna(subset=[col_num, 'Time_Numeric'])
    tau_stat, tau_p = stats.kendalltau(valid_data['Time_Numeric'], valid_data[col_num])
    print(f"2) Kendall's Tau-b Test (Trend): p-value = {tau_p:.4e}")
    if tau_p < 0.05:
        print("   * Significant: There is a monotonic trend over time.")
    else:
        print("   * Not Significant: Changes are NOT strictly monotonic (they fluctuate).")

    # 3. Dunn's Test
    if kw_p < 0.05:
        print(f"3) Dunn's Test with Bonferroni Correction (p-values):")
        dunn_df = valid_data[['Time_Period', col_num]]
        p_values = sp.posthoc_dunn(dunn_df, val_col=col_num, group_col='Time_Period', p_adjust='bonferroni')
        print(p_values.reindex(index=time_order, columns=time_order).round(4))
    else:
        print("3) Dunn's Test skipped (Kruskal-Wallis was not significant).")

# --- RUN REDDIT TESTS ---
print("\n" + "="*55 + "\n                  REDDIT DATA\n" + "="*55)
run_tests(reddit_df, 'Model_A_Num', 'REDDIT: Model A (Twitter RoBERTa)')
run_tests(reddit_df, 'Model_B_Num', 'REDDIT: Model B (General RoBERTa)')
run_tests(reddit_df, 'Manual_Num',  'REDDIT: Manual Coding')

# --- RUN TWITTER TESTS ---
print("\n\n" + "="*55 + "\n               TWITTER (X) DATA\n" + "="*55)
run_tests(twitter_df, 'Model_A_Num', 'TWITTER: Model A (Twitter RoBERTa)')
run_tests(twitter_df, 'Model_B_Num', 'TWITTER: Model B (General RoBERTa)')
run_tests(twitter_df, 'Manual_Num',  'TWITTER: Manual Coding')

# ---------------------------------------------------------
# 6. Visualize the Proportions
# ---------------------------------------------------------
print("\nGenerating visualizations...")
sns.set_theme(style="whitegrid")

# Create a 2x3 grid (Rows: Reddit/Twitter | Cols: Model A / Model B / Manual)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

def plot_proportions(ax, data, label_col, title):
    # Filter valid data
    plot_data = data.dropna(subset=[label_col]).copy()
    if len(plot_data) == 0:
        ax.set_title(title + " (No Data)")
        return
        
    counts = plot_data.groupby(['Time_Period', label_col]).size().unstack(fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0)
    
    # Ensure all sentiment columns exist for consistent coloring
    for col in valid_sentiments:
        if col not in proportions.columns:
            proportions[col] = 0
            
    proportions = proportions[['Negative', 'Neutral', 'Positive']].reindex(time_order)
    
    # Plot using fixed colors (Red, Grey/Light Blue, Dark Blue)
    proportions.plot(kind='bar', stacked=True, ax=ax, color=['#e63946', '#a8dadc', '#1d3557'], edgecolor='black', legend=False)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylabel('Proportion' if ax.get_subplotspec().colspan.start == 0 else '')
    ax.tick_params(axis='x', rotation=45)

# Plot Reddit
plot_proportions(axes[0, 0], reddit_df, model_a_col, 'Reddit: X/Twitter RoBERTa')
plot_proportions(axes[0, 1], reddit_df, model_b_col, 'Reddit: General RoBERTa')
plot_proportions(axes[0, 2], reddit_df, manual_col, 'Reddit: Human Expert')

# Plot Twitter
plot_proportions(axes[1, 0], twitter_df, model_a_col, 'Twitter: X/Twitter RoBERTa')
plot_proportions(axes[1, 1], twitter_df, model_b_col, 'Twitter: General RoBERTa')
plot_proportions(axes[1, 2], twitter_df, manual_col, 'Twitter: Human Expert')

# Add one universal legend for the whole chart
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, ['Negative', 'Neutral', 'Positive'], title='Sentiment', loc='center right', bbox_to_anchor=(0.99, 0.5), fontsize=12)

plt.tight_layout(rect=[0, 0, 0.93, 1]) # Make room for legend
plt.savefig('Platform_Split_Sentiments.png', dpi=300)
print("Saved visualization as 'Platform_Split_Sentiments.png'!")