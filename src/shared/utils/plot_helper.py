from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


class PlotHelper:
    @staticmethod
    def ensure_output_dir(output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def plot_target_distribution(df: pd.DataFrame, output_dir: Path) -> None:
        PlotHelper.ensure_output_dir(output_dir)
        plt.figure(figsize=(8, 5))
        sns.countplot(x="diagnosis", data=df)
        plt.title("Distribuição do diagnóstico")
        plt.xlabel("Diagnóstico (0 = Benigno, 1 = Maligno)")
        plt.ylabel("Quantidade")
        plt.tight_layout()
        plt.savefig(output_dir / "target_distribution.png")
        plt.close()

    @staticmethod
    def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
        PlotHelper.ensure_output_dir(output_dir)
        plt.figure(figsize=(18, 12))
        sns.heatmap(df.corr(), cmap="coolwarm")
        plt.title("Mapa de Correlação")
        plt.tight_layout()
        plt.savefig(output_dir / "correlation_heatmap.png")
        plt.close()

    @staticmethod
    def plot_confusion_matrix(
        y_test,
        y_pred,
        model_name: str,
        output_dir: Path,
    ) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Benigno", "Maligno"],
        )

        fig, ax = plt.subplots(figsize=(6, 5))
        disp.plot(ax=ax, colorbar=False)
        plt.title(f"Matriz de Confusão - {model_name}")
        plt.tight_layout()
        plt.savefig(
            output_dir / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        )
        plt.close()

    @staticmethod
    def plot_metrics_comparison(
        metrics_df: pd.DataFrame,
        output_dir: Path,
    ) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        df_plot = metrics_df.copy()

        df_plot["model_label"] = (
            df_plot["model_name"]
            .str.replace(" - GridSearchCV", "\nGridSearchCV", regex=False)
            .str.replace(" - Genetic Algorithm", "\nGenetic Algorithm", regex=False)
        )

        melted_df = df_plot.melt(
            id_vars=["model_label"],
            value_vars=["accuracy", "recall", "f1_score"],
            var_name="metric",
            value_name="score",
        )

        metric_labels = {
            "accuracy": "Accuracy",
            "recall": "Recall",
            "f1_score": "F1-Score",
        }

        melted_df["metric"] = melted_df["metric"].map(metric_labels)

        plt.figure(figsize=(12, 8))

        sns.barplot(
            data=melted_df,
            y="model_label",
            x="score",
            hue="metric",
            orient="h",
        )

        plt.title("Comparação de Métricas entre Modelos")
        plt.xlabel("Score")
        plt.ylabel("Modelo")
        plt.xlim(0.0, 1.05)
        plt.legend(title="Métrica", loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / "metrics_comparison.png")
        plt.close()

    @staticmethod
    def plot_feature_importance(
        importance_df: pd.DataFrame,
        top_n: int,
        output_dir: Path,
    ) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        top_features = (
            importance_df.head(top_n).sort_values(by="importance", ascending=True)
        )

        plt.figure(figsize=(10, 6))
        plt.barh(top_features["feature"], top_features["importance"])
        plt.title(f"Top {top_n} Features - Random Forest")
        plt.xlabel("Importância")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(output_dir / "random_forest_feature_importance.png")
        plt.close()

    @staticmethod
    def plot_summary_bar(explanation, output_dir: Path) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        plt.figure(figsize=(14, 8))
        shap.plots.bar(explanation, max_display=10, show=False)
        plt.gcf().set_size_inches(14, 8)
        plt.savefig(
            output_dir / "shap_summary_bar.png",
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()

    @staticmethod
    def plot_summary_beeswarm(explanation, output_dir: Path) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        plt.figure(figsize=(14, 8))
        shap.plots.beeswarm(explanation, max_display=10, show=False)
        plt.gcf().set_size_inches(14, 8)
        plt.savefig(
            output_dir / "shap_summary_beeswarm.png",
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()

    @staticmethod
    def plot_fitness_evolution(
        history_df: pd.DataFrame,
        output_dir: Path,
    ) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        plt.figure(figsize=(12, 6))

        sns.lineplot(
            data=history_df,
            x="generation",
            y="best_fitness",
            hue="model_key",
            style="experiment_name",
            marker="o",
        )

        min_fitness = history_df["best_fitness"].min()
        max_fitness = history_df["best_fitness"].max()

        plt.title("Evolução do Fitness por Geração")
        plt.xlabel("Geração")
        plt.ylabel("Melhor Fitness")
        plt.ylim(
            max(0.0, min_fitness - 0.01),
            min(1.0, max_fitness + 0.01),
        )
        plt.legend(title="Modelo / Experimento")
        plt.tight_layout()
        plt.savefig(output_dir / "genetic_algorithm_fitness_evolution.png")
        plt.close()
        
    @staticmethod
    def plot_optimization_method_comparison(
        metrics_df: pd.DataFrame,
        output_dir: Path,
    ) -> None:
        PlotHelper.ensure_output_dir(output_dir)

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=metrics_df,
            x="model_key",
            y="f1_score",
            hue="optimization_method",
        )

        plt.title("Comparação de F1-Score por Método de Otimização")
        plt.xlabel("Modelo")
        plt.ylabel("F1-Score")
        plt.ylim(0.0, 1.05)
        plt.legend(title="Método")
        plt.tight_layout()
        plt.savefig(output_dir / "optimization_method_f1_comparison.png")
        plt.close()