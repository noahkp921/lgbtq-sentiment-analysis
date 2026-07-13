import os
import pandas as pd
import numpy as np
import scipy.stats as stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading data...")
# DYNAMIC PATH FIX: Find the CSV file relative to the script's actual location
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "FINAL_combined_sentiment_results.csv")

df = pd.read_csv(csv_path, low_memory=False)

# 1. Define Column Names 
model_a_col = 'model_A_label (Twitter Roberta)'
model_b_col = 'model_B_label(General Roberta)'
manual_col = 'MANUAL_CODE'
source_col = 'source_file'

# 2. Clean the Manual Coding Column
valid_sentiments = ['Negative', 'Neutral', 'Positive']
df[manual_col] = df[manual_col].astype(str).str.strip().str.capitalize()
df.loc[~df[manual_col].isin(valid_sentiments), manual_col] = np.nan

# 3. Define the Time Periods chronologically with COVID in ALL CAPS
def get_time_period(filename):
    filename = str(filename).lower()
    if 'pretrump' in filename: return 'Pre-Trump'
    if 'precovid' in filename: return 'Pre-COVID'
    if 'postcovid' in filename: return 'Post-COVID'
    if 'covid' in filename: return 'COVID'
    return 'Unknown'

df['Time_Period'] = df[source_col].apply(get_time_period)
time_order = ['Pre-Trump', 'Pre-COVID', 'COVID', 'Post-COVID']

# Filter the dataframe to split platforms correctly
df['Platform'] = df[source_col].apply(lambda x: 'Reddit' if 'Reddit' in str(x) else 'X/Twitter')

# Separate dataframes for visualization
reddit_df = df[df['Platform'] == 'Reddit']
twitter_df = df[df['Platform'] == 'X/Twitter']

# Set up the plotting grid (2 rows for platforms, 3 columns for methods)
fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharey=True)

def plot_proportions(ax, sub_df, label_col, title):
    # Filter out missing records for this classification method
    clean_df = sub_df.dropna(subset=[label_col])
    
    # Calculate group counts and normalize into percentages/proportions
    counts = clean_df.groupby(['Time_Period', label_col]).size().unstack(fill_value=0)
    proportions = counts.div(counts.sum(axis=1), axis=0)
    
    # Make sure all three sentiment categories exist in columns for consistent coloring
    for col in valid_sentiments:
        if col not in proportions.columns:
            proportions[col] = 0
            
    proportions = proportions[['Negative', 'Neutral', 'Positive']].reindex(time_order)
    
    # Plot using fixed colors (Red, Grey/Light Blue, Dark Blue)
    proportions.plot(kind='bar', stacked=True, ax=ax, color=['#e63946', '#a8dadc', '#1d3557'], edgecolor='black', legend=False)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('')  # Removed "Time_Period" label string entirely
    ax.set_ylabel('Proportion' if ax.get_subplotspec().colspan.start == 0 else '')
    ax.tick_params(axis='x', rotation=45)

# Plot Reddit Row
plot_proportions(axes[0, 0], reddit_df, model_a_col, 'Reddit: X/Twitter RoBERTa')
plot_proportions(axes[0, 1], reddit_df, model_b_col, 'Reddit: General RoBERTa')
plot_proportions(axes[0, 2], reddit_df, manual_col, 'Reddit: Human Expert')

# Plot X/Twitter Row
plot_proportions(axes[1, 0], twitter_df, model_a_col, 'X/Twitter: X/Twitter RoBERTa')
plot_proportions(axes[1, 1], twitter_df, model_b_col, 'X/Twitter: General RoBERTa')
plot_proportions(axes[1, 2], twitter_df, manual_col, 'X/Twitter: Human Expert')

# Add one single horizontal legend at the bottom of the canvas in a single line
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, ['Negative', 'Neutral', 'Positive'], title='Sentiment Category', 
           loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=11, title_fontsize=12)

# Adjust layout bounding box to leave room for the bottom line legend
plt.tight_layout()
plt.subplots_adjust(bottom=0.15, hspace=0.3)

# Save visualization
output_filename = os.path.join(script_dir, 'Platform_Split_Sentiments.jpg')
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"Visualization updated and saved as '{output_filename}'.")