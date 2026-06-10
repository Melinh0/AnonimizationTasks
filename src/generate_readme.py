from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, SelectFromModel, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
CONFIG_PATH = ROOT / "src" / "anonimization.json"
ORIGINAL_PATH = DATA_DIR / "sepsis_icu_synthetic.csv"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def import_anonymization_module(path):
    spec = importlib.util.spec_from_file_location("anonimization", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_dataset(path):
    df = pd.read_csv(path)
    if "subject_id" in df.columns:
        df = df.drop(columns=["subject_id"])
    return df


def apply_drops(df, columns_to_drop):
    return df.drop(columns=columns_to_drop, errors="ignore")


def preprocess(df):
    y = df["sepsis_label"].astype(int)
    X = df.drop(columns=["sepsis_label"])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["string", "object"]).columns.tolist()
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformer = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])
    X_transformed = transformer.fit_transform(X)
    feature_names = transformer.get_feature_names_out()
    feature_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
    return X_transformed, y.to_numpy(), feature_names


def select_features(X, y, feature_names):
    k = min(12, X.shape[1])
    selector = SelectKBest(mutual_info_classif, k=k).fit(X, y)
    mutual_scores = selector.scores_
    mutual_top = selector.get_support(indices=True)
    logistic = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=500, random_state=42)
    logistic.fit(X, y)
    logistic_coef = np.abs(logistic.coef_[0])
    logistic_top = np.argsort(logistic_coef)[::-1][:k]
    selector_l1 = SelectFromModel(logistic, threshold="median").fit(X, y)
    l1_support = selector_l1.get_support()
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    rf_importance = rf.feature_importances_
    rf_top = np.argsort(rf_importance)[::-1][:k]
    selected_indices = {
        "mutual_info": mutual_top,
        "l1_logistic": logistic_top,
        "rf_importance": rf_top,
    }
    return {
        "feature_names": feature_names,
        "mutual_info": {
            "scores": mutual_scores,
            "top_indices": mutual_top,
        },
        "l1_logistic": {
            "scores": logistic_coef,
            "support": l1_support,
            "top_indices": logistic_top,
        },
        "rf_importance": {
            "scores": rf_importance,
            "top_indices": rf_top,
        },
        "selected_indices": selected_indices,
    }


def evaluate_model(X, y, indices):
    if len(indices) == 0:
        return 0.0, 0.0
    X_selected = X[:, indices]
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.3, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=500, solver="liblinear", random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    accuracy = float(np.mean(y_pred == y_test))
    auc = float(roc_auc_score(y_test, y_proba))
    return accuracy, auc


def roc_auc_score(y_true, y_score):
    from sklearn.metrics import roc_auc_score as func
    return func(y_true, y_score)


def build_report(dataset_label, results, X, y):
    accuracy_map = {}
    auc_map = {}
    for key, data in results["selected_indices"].items():
        accuracy, auc = evaluate_model(X, y, data)
        accuracy_map[key] = accuracy
        auc_map[key] = auc
    return {
        "label": dataset_label,
        "results": results,
        "accuracy": accuracy_map,
        "auc": auc_map,
    }


def plot_top_features(original_report, anon_report):
    fig, axes = plt.subplots(3, 2, figsize=(18, 18))
    methods = ["mutual_info", "l1_logistic", "rf_importance"]
    titles = ["Informação Mútua", "Regressão Logística L1", "Random Forest"]
    for row, method in enumerate(methods):
        for col, report in enumerate([original_report, anon_report]):
            ax = axes[row, col]
            data = report["results"][method]
            names = report["results"]["feature_names"]
            if method == "l1_logistic":
                scores = data["scores"]
                order = np.argsort(scores)[::-1][:10]
            else:
                scores = data["scores"]
                order = data["top_indices"]
            labels = [names[i] for i in order]
            values = [float(scores[i]) for i in order]
            ax.barh(labels[::-1], values[::-1], color="#2e7d32" if col == 0 else "#1565c0")
            ax.set_title(f"{titles[row]} - {report['label']}")
            ax.set_xlabel("Importância")
            ax.set_ylabel("Atributos")
    fig.tight_layout()
    path = REPORT_DIR / "top_features_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_performance(original_report, anon_report):
    method_labels = {
        "mutual_info": "Informação Mútua",
        "l1_logistic": "Regressão Logística L1",
        "rf_importance": "Random Forest",
    }
    rows = []
    for report in [original_report, anon_report]:
        for method in report["results"]["selected_indices"]:
            rows.append({
                "Dataset": report["label"],
                "Method": method_labels.get(method, method),
                "Acurácia": report["accuracy"][method],
                "AUC": report["auc"][method],
            })
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.barplot(data=df, x="Method", y="Acurácia", hue="Dataset", ax=axes[0])
    sns.barplot(data=df, x="Method", y="AUC", hue="Dataset", ax=axes[1])
    axes[0].set_title("Acurácia dos modelos por dataset e método de seleção")
    axes[0].set_xlabel("Método de seleção de features")
    axes[0].set_ylabel("Acurácia")
    axes[1].set_title("AUC dos modelos por dataset e método de seleção")
    axes[1].set_xlabel("Método de seleção de features")
    axes[1].set_ylabel("AUC")
    axes[0].legend(title="Dataset")
    axes[1].legend(title="Dataset")
    fig.tight_layout()
    path = REPORT_DIR / "model_performance_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path, df


def render_markdown(performance_df, original_report, anon_report, top_path, perf_path, anon_path):
    method_labels = {
        "mutual_info": "Informação Mútua",
        "l1_logistic": "Regressão Logística L1",
        "rf_importance": "Random Forest",
    }
    lines = [
        "# Anonimização e Seleção de Features",
        "Este repositório compara o desempenho de métodos de seleção de características em um dataset original e em sua versão anonimizada.",
        "## Instruções de execução",
        "1. Ative o ambiente virtual:",
        "```bash",
        "source .venv/bin/activate",
        "```",
        "2. Execute o script de geração de relatório:",
        "```bash",
        "python src/generate_readme.py",
        "```",
        "3. Os gráficos e o README atualizado serão gerados automaticamente.",
        "## Dados usados",
        f"- Dataset original: `{ORIGINAL_PATH.relative_to(ROOT)}`",
        f"- Dataset anonimizado: `{anon_path.relative_to(ROOT)}`",
        "Os dois datasets mantêm as mesmas colunas; o dataset anonimizado preserva o esquema e altera os valores das colunas exceto o rótulo `sepsis_label`.",
        "## Resultados principais",
        "O relatório compara seleções de features e desempenho de classificação entre os dois datasets.",
        "## Desempenho por método",
        "| Dataset | Método | Acurácia | AUC |",
        "|---|---|---|---|",
    ]
    for row in performance_df.itertuples(index=False):
        lines.append(f"| {row.Dataset} | {row.Method} | {row.Acurácia:.4f} | {row.AUC:.4f} |")
    lines.extend([
        "## Gráficos gerados",
        "### Importância das principais características",
        "O gráfico abaixo mostra, para cada método de seleção de features, quais atributos foram considerados mais relevantes no dataset original e no dataset anonimizado.",
        f"![Comparação de top features]({top_path.relative_to(ROOT)})",
        "### Desempenho dos modelos",
        "O gráfico abaixo compara a acurácia e a AUC dos modelos treinados com as features selecionadas pelos diferentes algoritmos em cada dataset.",
        f"![Comparação de desempenho]({perf_path.relative_to(ROOT)})",
        "## Seleções de features",
        "### Original",
    ])
    for method in original_report["results"]["selected_indices"]:
        label = method_labels.get(method, method)
        if method == "l1_logistic":
            selected = original_report["results"][method]["support"]
            names = [original_report["results"]["feature_names"][i] for i, val in enumerate(selected) if val]
        else:
            indices = original_report["results"][method]["top_indices"]
            names = [original_report["results"]["feature_names"][i] for i in indices]
        lines.append(f"- **{label}**: {', '.join(names[:10])}")
    lines.extend(["### Anonimizado",])
    for method in anon_report["results"]["selected_indices"]:
        label = method_labels.get(method, method)
        if method == "l1_logistic":
            selected = anon_report["results"][method]["support"]
            names = [anon_report["results"]["feature_names"][i] for i, val in enumerate(selected) if val]
        else:
            indices = anon_report["results"][method]["top_indices"]
            names = [anon_report["results"]["feature_names"][i] for i in indices]
        lines.append(f"- **{label}**: {', '.join(names[:10])}")
    lines.append("## Conclusão")
    lines.append("A comparação mostra se a versão anonimizada do dataset preserva características úteis para a seleção de features e para a tarefa de classificação, mesmo após a anonimização.")
    lines.append("A análise deve ser interpretada verificando se os algoritmos escolhem grupos semelhantes de variáveis e se o desempenho de acurácia/AUC permanece compatível.")
    README_PATH = ROOT / "README.md"
    README_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_json(CONFIG_PATH)
    anonymization = import_anonymization_module(ROOT / "src" / "anonimization.py")
    anon_path = anonymization.generate_anonymized_csv(config_path=CONFIG_PATH)
    original_df = apply_drops(load_dataset(ORIGINAL_PATH), config["columns_to_drop"])
    anon_df = apply_drops(load_dataset(anon_path), config["columns_to_drop"])
    X_orig, y_orig, names_orig = preprocess(original_df)
    X_anon, y_anon, names_anon = preprocess(anon_df)
    results_orig = select_features(X_orig, y_orig, names_orig)
    results_anon = select_features(X_anon, y_anon, names_anon)
    original_report = build_report("Original", results_orig, X_orig, y_orig)
    anon_report = build_report("Anonimizado", results_anon, X_anon, y_anon)
    top_path = plot_top_features(original_report, anon_report)
    perf_path, perf_df = plot_performance(original_report, anon_report)
    render_markdown(perf_df, original_report, anon_report, top_path, perf_path, anon_path)


if __name__ == "__main__":
    main()
