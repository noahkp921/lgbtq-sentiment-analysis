import os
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
# Dynamic path resolution to find file relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "FINAL_combined_sentiment_results.csv")

df = pd.read_csv(csv_path, low_memory=False)

# Define column names
model_a_col = 'model_A_label (Twitter Roberta)'
model_b_col = 'model_B_label(General Roberta)'
manual_col = 'MANUAL_CODE'

# Standardize manual codes to match ('Negative', 'Neutral', 'Positive')
valid_sentiments = ['Negative', 'Neutral', 'Positive']
df[manual_col] = df[manual_col].astype(str).str.strip().str.capitalize()
df.loc[~df[manual_col].isin(valid_sentiments), manual_col] = np.nan

# FIXED: Check for 'postcovid' BEFORE 'covid' so they don't overlap!
def get_time_period(filename):
    filename = str(filename).lower()
    if 'pretrump' in filename: return 'Pre-Trump'
    if 'precovid' in filename: return 'Pre-COVID'
    if 'postcovid' in filename: return 'Post-COVID'
    if 'covid' in filename: return 'COVID'
    return 'Unknown'

df['Time_Period'] = df['source_file'].apply(get_time_period)
time_order = ['Pre-Trump', 'Pre-COVID', 'COVID', 'Post-COVID']
df = df[df['Time_Period'].isin(time_order)]

# ---------------------------------------------------------
# 1. Plotting Configuration (1 Row, 3 Columns)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# Define shared color configuration mapping
sentiment_colors = {
    'Negative': '#e63946',  # Red
    'Neutral': '#a8dadc',   # Muted Blue / Teal
    'Positive': '#1d3557'   # Dark Navy Blue
}

def plot_proportions(ax, model_label_col, title, is_leftmost=False):
    # Filter out empty or unclassified labels for the targeted method
    clean_df = df.dropna(subset=[model_label_col])
    clean_df = clean_df[~clean_df[model_label_col].isin(['Error', 'str'])]
    
    # Calculate group totals and normalize into distribution percentages
    counts = clean_df.groupby(['Time_Period', model_label_col]).size().unstack(fill_value=0)
    
    # Ensure missing classification columns exist (e.g. Model B has no neutral) to protect color structure
    for col in valid_sentiments:
        if col not in counts.columns:
            counts[col] = 0
            
    proportions = counts.div(counts.sum(axis=1), axis=0)
    proportions = proportions[['Negative', 'Neutral', 'Positive']].reindex(time_order)
    
    # Create the color tracking configuration array directly out of actual columns present
    present_sentiments = proportions.columns.tolist()
    bar_colors = [sentiment_colors[s] for s in present_sentiments]
    
    # Plot as stacked bars with explicit styling
    proportions.plot(kind='bar', stacked=True, ax=ax, color=bar_colors, edgecolor='black', legend=False)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('', fontsize=12)  # Changed to "Time Frame"
    
    # Apply Y-Axis Label uniquely on the leftmost edge graph boundary
    if is_leftmost:
        ax.set_ylabel('Proportion of Posts', fontsize=12)
    else:
        ax.set_ylabel('')
        
    ax.tick_params(axis='x', rotation=0)

# Render all 3 graphs into the canvas grid sequence
plot_proportions(axes[0], model_a_col, 'Twitter RoBERTa', is_leftmost=True)
plot_proportions(axes[1], model_b_col, 'General RoBERTa', is_leftmost=False)
plot_proportions(axes[2], manual_col, 'Human Expert', is_leftmost=False)

# Generate a unified, horizontal legend layout pinned neatly below all graphs
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, ['Negative', 'Neutral', 'Positive'], title='Sentiment', 
           loc='lower center', bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=11, title_fontsize=12)

# Save visualization layout cleanups
plt.tight_layout()

# Save final output file
output_path = os.path.join(script_dir, 'Sentiment_Proportions_Over_Time.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Visualization updated successfully and saved to: {output_path}")