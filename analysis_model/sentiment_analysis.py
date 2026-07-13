import pandas as pd
import glob
import os
from transformers import pipeline

# 1. Define Both Models
MODEL_A_NAME = "cardiffnlp/twitter-roberta-base-sentiment"
MODEL_B_NAME = "siebert/sentiment-roberta-large-english"

print("Loading Model A (Twitter RoBERTa)...")
pipeline_A = pipeline("sentiment-analysis", model=MODEL_A_NAME, tokenizer=MODEL_A_NAME)

print("Loading Model B (General RoBERTa)...")
pipeline_B = pipeline("sentiment-analysis", model=MODEL_B_NAME, tokenizer=MODEL_B_NAME)

MAPPING_A = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}

# 2. Preprocessing Function 
def preprocess(text):
    if pd.isna(text):
        return ""
    new_text = []
    for t in str(text).split(" "):
        t = '@user' if t.startswith('@') and len(t) > 1 else t
        t = 'http' if t.startswith('http') else t
        new_text.append(t)
    return " ".join(new_text)

# 3. Processing Function for Both Models
def get_dual_sentiment(text):
    if not text or str(text).strip() == "":
        return None, None, None, None
    try:
        # Truncate to 512 tokens to prevent length errors on long Reddit posts
        res_A = pipeline_A(text, truncation=True, max_length=512)[0]
        res_B = pipeline_B(text, truncation=True, max_length=512)[0]
        
        label_A = MAPPING_A.get(res_A['label'], res_A['label'])
        score_A = res_A['score']
        
        label_B = res_B['label'].capitalize() 
        score_B = res_B['score']
        
        return label_A, score_A, label_B, score_B
    except Exception as e:
        return "Error", 0.0, "Error", 0.0

# 4. Loop Through Your Spreadsheets
# This will find all 8 CSVs in the same folder as this script
file_paths = glob.glob("*.csv") 
all_data = []

for file in file_paths:
    print(f"\nProcessing {file}...")
    
    # Read the CSV
    df = pd.read_csv(file) 
    
    # Preprocess targeting your specific column: 'Body_Text'
    df['cleaned_text'] = df['Body_Text'].apply(preprocess) 
    
    # Apply dual sentiment scoring
    df[['model_A_label', 'model_A_score', 'model_B_label', 'model_B_score']] = df.apply(
        lambda row: pd.Series(get_dual_sentiment(row['cleaned_text'])), axis=1
    )
    
    # Add an identifier column so you know which era/platform this row came from
    df['source_file'] = os.path.basename(file)
    all_data.append(df)

# 5. Export Combined Data to CSV
print("\nCombining all files...")
final_df = pd.concat(all_data, ignore_index=True)
final_df.to_csv("FINAL_combined_sentiment_results.csv", index=False)
print("Finished! Saved all data to 'FINAL_combined_sentiment_results.csv'")