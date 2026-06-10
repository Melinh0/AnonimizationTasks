import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from diffprivlib.mechanisms import Laplace
import kagglehub
from kagglehub import KaggleDatasetAdapter

def drop_columns(df, columns_to_drop):
    df.drop(columns=columns_to_drop, inplace=True, errors='ignore')

def anonymize_string(value, salt, length=12):
    text = str(value)
    digest = hashlib.sha256(f"{text}{salt}".encode("utf-8")).hexdigest()
    return digest[:length]

def anonymize_columns(df, columns_to_anonymize, epsilon=0.5, random_seed=42):
    for col in columns_to_anonymize:
        if col not in df.columns:
            print(f"Coluna '{col}' não encontrada no DataFrame. Pulando anonimização para esta coluna.")
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            col_min = df[col].min()
            col_max = df[col].max()
            sensitivity = float(col_max - col_min) if not pd.isna(col_max) else 0.0
            mech = Laplace(epsilon=epsilon, sensitivity=sensitivity)
            df[col] = df[col].apply(lambda x: mech.randomise(x) if not pd.isna(x) else x)
        else:
            salt = f"{random_seed}_{col}"
            df[col] = df[col].astype(str).apply(lambda x: anonymize_string(x, salt))
    return df

def load_config(config_path):
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def ensure_dataset_exists(data_name, data_dir="data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    file_path = data_dir / data_name
    if not file_path.exists():
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "sinanshereef/mimic-iv-style-icu-dataset-for-sepsis-prediction",
            data_name,
        )
        df.to_csv(file_path, index=False)
    return file_path


def generate_anonymized_csv(config_path, data_dir="data", output_dir="anonymization", epsilon=0.5, random_seed=42):
    config = load_config(config_path)
    data_name = config["data_name"]
    dataset_path = ensure_dataset_exists(data_name, data_dir)
    df = pd.read_csv(dataset_path)
    drop_columns(df, config.get("columns_to_drop", []))
    df = anonymize_columns(df, config.get("columns_to_anonymize", []), epsilon=epsilon, random_seed=random_seed)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(output_dir) / f"anonym_{data_name}"
    df.to_csv(output_path, index=False)
    print(f"Arquivo anonimizado salvo em: {output_path}")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera um CSV anonimizado a partir de um arquivo JSON de configuração.")
    
    parser.add_argument("-c", "--config", type=str, default="src/anonimization.json", help="Caminho do arquivo JSON de configuração")
    parser.add_argument("--data-dir", type=str, default="data", help="Pasta de dados de entrada")
    parser.add_argument("--output-dir", type=str, default="anonymization", help="Pasta de saída do CSV anonimizado")
    parser.add_argument("--epsilon", type=float, default=0.5, help="Parâmetro epsilon para Laplace")
    parser.add_argument("--random-seed", type=int, default=42, help="Semente para anonimização de strings")
    args = parser.parse_args()

    generate_anonymized_csv(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epsilon=args.epsilon,
        random_seed=args.random_seed,
    )
