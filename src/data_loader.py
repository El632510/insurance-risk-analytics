import pandas as pd
import os

def load_insurance_data(file_path: str) -> pd.DataFrame:
    """
    Loads the historical AlphaCare insurance data from a specified file path.
    Includes validation checks to ensure the file exists.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ Error: The file path '{file_path}' does not exist.")
        
    print(f"🔄 Loading AlphaCare dataset from: {file_path}...")
    
    # Using '|' as delimiter since it is a pipe-separated historical file
    df = pd.read_csv(file_path, sep='|', low_memory=False)
    
    print(f"✅ Successfully loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def basic_inspection(df: pd.DataFrame):
    """
    Performs initial data quality inspections on the insurance records.
    """
    print("\n" + "="*50)
    print("📋 DATASET OVERVIEW & QUALITY SUMMARY")
    print("="*50)
    
    print("\n🔹 1. First 5 rows of data:")
    print(df.head())
    
    print("\n🔹 2. Data Types and Schema Info:")
    print(df.info())
    
    print("\n🔹 3. Total Missing Values per Column:")
    missing_vals = df.isnull().sum()
    print(missing_vals[missing_vals > 0] if missing_vals.sum() > 0 else "No missing values found! 🎉")
    print("="*50)

if __name__ == "__main__":
    # Pointing directly to your exact file inside the data directory
    DATA_PATH = os.path.join("data", "MachineLearningRating_v3.txt") 
    
    try:
        insurance_df = load_insurance_data(DATA_PATH)
        basic_inspection(insurance_df)
    except Exception as e:
        print(e)