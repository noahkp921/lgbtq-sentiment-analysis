import pandas as pd

# The exact file name provided
file_name = "Copy of FINAL_combined_sentiment_results - FINAL_combined_sentiment_results.csv.csv"

def encode_users_and_authors(file_path, columns_to_encode=['user', 'author']):
    """
    Reads a CSV, creates a shared numeric encoding for multiple user columns,
    and saves the result to a new CSV.
    """
    try:
        # Load the CSV file
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        
        # Verify both columns exist in the DataFrame
        missing_cols = [col for col in columns_to_encode if col not in df.columns]
        if missing_cols:
            print(f"Error: The following columns were not found: {missing_cols}")
            print(f"Available columns are: {list(df.columns)}")
            return
            
        # 1. Combine all unique names from both columns to create a master list
        print(f"Extracting unique names across {columns_to_encode}...")
        all_unique_names = pd.concat([df[col] for col in columns_to_encode]).dropna().unique()
        
        # 2. Create a dictionary mapping each unique name to a unique integer ID
        name_to_id_mapping = {name: idx for idx, name in enumerate(all_unique_names)}
        
        # 3. Apply the mapping to each column and create new encoded columns
        for col in columns_to_encode:
            encoded_col_name = f"{col}_encoded"
            df[encoded_col_name] = df[col].map(name_to_id_mapping)
            # If there are missing/NaN values, they will remain as NaN. 
            # You can optionally fill them with -1 using: df[encoded_col_name].fillna(-1, inplace=True)
            print(f"Created new encoded column: '{encoded_col_name}'")
            
        # Save the updated DataFrame to a new CSV
        output_file = "encoded_sentiment_results.csv"
        df.to_csv(output_file, index=False)
        
        print(f"\nSuccess! Shared encoding applied.")
        print(f"Total unique users/authors identified across both columns: {len(name_to_id_mapping)}")
        print(f"Saved the updated dataset to: {output_file}")
        
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please ensure it is in the same directory as this script.")

# --- Execution ---
encode_users_and_authors(file_name, columns_to_encode=['user', 'author'])