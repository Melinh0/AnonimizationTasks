import hashlib
import pandas as pd
from diffprivlib.mechanisms import Laplace
from faker import Faker
import json
import kagglehub
import os
from kagglehub import KaggleDatasetAdapter
import argparse

def drop_columns(df, columns_to_drop):
    df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

def anonymize_string(value, salt, length=12):
    text = str(value)
    digest = hashlib.sha256(f"{text}{salt}".encode("utf-8")).hexdigest()
    return digest[:length]

def anonymize_columns(df, columns_to_anonymize, epsilon=0.5, random_seed=42):
    Faker.seed(random_seed)
    fake = Faker()

    for col in columns_to_anonymize:
        if col not in df.columns:
            print(f"Coluna '{col}' não encontrada no DataFrame. Pulando anonimização para esta coluna.")
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            col_min = df[col].min()
            col_max = df[col].max()
            sensitivity = col_max - col_min
            mech = Laplace(epsilon=epsilon, sensitivity=sensitivity)
            df[f'{col}_anon'] = df[col].apply(lambda x: mech.randomise(x))
        else:
            salt = f"{random_seed}_{col}"
            df[f'{col}_anon'] = df[col].astype(str).apply(
                lambda x: anonymize_string(x, salt)
            )

        df.drop(columns=[col], inplace=True)
    return df

def process_data_payload(input_data):
    data = json.loads(input_data) 
    datapath = f"data/{data['data_name']}"
    df = pd.read_csv(datapath)
    drop_columns(df, data['columns_to_drop'])
    df = anonymize_columns(df, data['columns_to_anonymize'])
    output_path = f"anonymization/anonym_{data['data_name']}"
    df.to_csv(output_path, index=False)
    print(f"Arquivo anonimizado salvo em: {output_path}")

if __name__ == "__main__":
        # 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="Load a specific file from the downloaded Sepsis dataset.")
    
    # 2. Add the file argument (Required)
    parser.add_argument(
        '-f', '--file', 
        type=str, 
        required=True, 
        help="The specific filename inside the dataset to load (e.g., dataset.csv)"
    )
    
    # Parse the arguments from the command line
    args = parser.parse_line = parser.parse_args()

    with open(args.file, 'r') as f:
        input_data = f.read()
    
    file_path = "sepsis_icu_synthetic.csv"
    if not os.path.exists(f"data/{file_path}"):
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "sinanshereef/mimic-iv-style-icu-dataset-for-sepsis-prediction",
            file_path)
        df.to_csv(f"data/{file_path}", index=False)
    process_data_payload(input_data)