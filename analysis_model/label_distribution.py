import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Loading data...")
# Dynamic path resolution to find file relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "FINAL_combined_sentiment_results.csv")

# Load dataset
df = pd.read_csv(csv_path, low_memory=False)

# Define target columns
model_a_col = 'model_A_label (Twitter Roberta)'
model_b_col = 'model_B_label(General Roberta)'
manual_col = 'MANUAL_CODE'

# Standardize manual expert codes to match ('Negative', 'Neutral', 'Positive')
valid_sentiments = ['Negative', 'Neutral', 'Positive']
df[manual_col] = df[manual_col].astype(str).str.strip().str.capitalize()
df.loc[~df[manual_col].isin(valid_sentiments), manual_col] = np.nan

# Define shared color configuration mapping
sentiment_colors = {
    'Negative': '#e63946',  # Red
    'Neutral': '#a8dadc',   # Muted Teal / Grey Blue
    'Positive': '#1d3557'   # Dark Navy Blue
}

# ---------------------------------------------------------
# Plotting Configuration (1 Row, 3 Columns)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 8), sharey=True)

def plot_distribution(ax, column_name, title, is_leftmost=False):
    # Filter out missing records, strings, or error tags
    clean_df = df.dropna(subset=[column_name])
    clean_df = clean_df[clean_df[column_name].isin(valid_sentiments)]
    
    # Calculate value counts and convert to proportions
    counts = clean_df[column_name].value_counts()
    
    # Ensure all three sentiment categories exist in order to lock down graph color integrity
    for s in valid_sentiments:
        if s not in counts:
            counts[s] = 0
            
    # Sort order systematically
    counts = counts.reindex(valid_sentiments)
    proportions = counts / counts.sum()
    
    # Extract corresponding hex colors for elements present
    bar_colors = [sentiment_colors[s] for s in valid_sentiments]
    
    # Generate the bar plot
    bars = ax.bar(valid_sentiments, proportions, color=bar_colors, edgecolor='black')
    
    # Add percentage labels above each bar for clean data transparency
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height*100:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Apply Y-Axis Label uniquely on the leftmost edge plot boundary
    if is_leftmost:
        ax.set_ylabel('Proportion of Posts', fontsize=12)
    else:
        ax.set_ylabel('')
        
    ax.set_ylim(0, 1.1)  # Leave room above the bars for text labels
    ax.tick_params(axis='x', labelsize=11)

# Render all 3 distributions into the canvas grid sequence
plot_distribution(axes[0], model_a_col, 'Twitter RoBERTa', is_leftmost=True)
plot_distribution(axes[1], model_b_col, 'General RoBERTa', is_leftmost=False)
plot_distribution(axes[2], manual_col, 'Human Expert', is_leftmost=False)

# Generate a horizontal, unified legend layout pinned cleanly below the row 
# Using proxy handles matching the static colors to cleanly capture the full palette mapping
dummy_handles = [plt.Rectangle((0,0),1,1, color=sentiment_colors[s], ec="black") for s in valid_sentiments]
fig.legend(dummy_handles, valid_sentiments, title='Sentiment Category', 
           loc='lower center', bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=11, title_fontsize=12)

# Clean up layout padding
plt.tight_layout()

# Save final output visualization figure
output_path = os.path.join(script_dir, 'Model_Label_Distributions.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Distribution visualization successfully saved to: {output_path}")