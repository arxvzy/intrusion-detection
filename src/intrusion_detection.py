"""
Intrusion Detection (NSL-KDD style data) - reimplementation.

Pipeline (mengikuti alur notebook acuan "Understanding Intrusion Detection",
Kaggle - anirudh257, dengan perbaikan implementasi):

  1. Load & preprocessing (encoding kategorikal, label encoding)
  2. Eksperimen A : semua fitur (baseline)
  3. Eksperimen B : buang fitur dengan standar deviasi terkecil
  4. Seleksi fitur : gabungan top-N feature importance dari 4 model ensemble
  5. Eksperimen C : fitur hasil ensemble - fitur berkorelasi tinggi
                    (+ MLP sebagai tambahan)
  6. Simpan metrik (CSV/JSON) dan grafik ke folder results/

Contoh pemakaian:
    python src/intrusion_detection.py --train data/Train_data.csv \
                                      --test  data/test_data.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # aman dijalankan tanpa layar (server / Kaggle / Colab)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "xAttack"
SEED = 42


# --------------------------------------------------------------------------
# 1. Data loading & preprocessing
# --------------------------------------------------------------------------
def load_data(train_path: str, test_path: str):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    # file test dari Kaggle membawa kolom indeks "Unnamed: 0"
    df_test = df_test.drop(columns=["Unnamed: 0"], errors="ignore")
    df_train = df_train.drop(columns=["Unnamed: 0"], errors="ignore")
    return df_train, df_test


def preprocess(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """Encoder DI-FIT HANYA pada data latih, lalu diterapkan ke data uji.

    (Notebook acuan memanggil fit_transform pada data uji juga, sehingga
    kode hasil encoding bisa berbeda antara train dan test.)
    """
    X_train = df_train.drop(columns=[TARGET]).copy()
    X_test = df_test.drop(columns=[TARGET]).copy()

    cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = enc.fit_transform(X_train[cat_cols])
        X_test[cat_cols] = enc.transform(X_test[cat_cols])

    le = LabelEncoder()
    y_train = le.fit_transform(df_train[TARGET])
    y_test = le.transform(df_test[TARGET])

    # fitur konstan (std = 0, mis. num_outbound_cmds) tidak informatif
    const_cols = X_train.columns[X_train.std(axis=0) == 0].tolist()
    X_train = X_train.drop(columns=const_cols)
    X_test = X_test.drop(columns=const_cols)

    return X_train, X_test, y_train, y_test, le, const_cols, cat_cols


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------
def make_models(fast: bool = False) -> dict:
    gb_trees = 50 if fast else 200
    return {
        "Adaboost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED),
            n_estimators=100,
            learning_rate=1.0,
            random_state=SEED,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10, criterion="entropy", max_features="sqrt",
            bootstrap=True, random_state=SEED, n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10, criterion="gini", max_features="sqrt",
            bootstrap=False, random_state=SEED, n_jobs=-1,
        ),
        "GradientBoost": GradientBoostingClassifier(
            learning_rate=0.1, n_estimators=gb_trees,
            max_features="sqrt", random_state=SEED,
        ),
    }


def make_baseline():
    # Notebook acuan memakai LinearRegression (skor = R^2, bukan akurasi).
    # Untuk klasifikasi 5 kelas dipakai LogisticRegression agar skornya
    # benar-benar akurasi dan sebanding dengan model lain.
    return make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)
    )


def make_mlp(fast: bool = False):
    layers = (64, 32) if fast else (256, 128)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=layers, solver="adam", early_stopping=True,
            max_iter=200, random_state=SEED,
        ),
    )


# --------------------------------------------------------------------------
# 3. Evaluation helpers
# --------------------------------------------------------------------------
def evaluate(name, model, Xtr, ytr, Xte, yte, stage, store):
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    pred = model.predict(Xte)
    row = {
        "stage": stage,
        "model": name,
        "n_features": Xtr.shape[1],
        "accuracy": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, average="macro"),
        "fit_time_s": round(fit_s, 2),
    }
    store.append(row)
    print(f"[{stage}] {name:<14} acc={row['accuracy']:.4f} "
          f"macroF1={row['macro_f1']:.4f} time={fit_s:.1f}s "
          f"({Xtr.shape[1]} fitur)")
    return model, pred


# --------------------------------------------------------------------------
# 4. Feature selection
# --------------------------------------------------------------------------
def low_std_features(X: pd.DataFrame, n_drop: int, exclude: list[str]) -> list[str]:
    """n fitur kontinu dengan standar deviasi terkecil.

    `exclude` = kolom diskrit/biner yang tidak diikutkan (std kecil memang
    wajar untuk fitur diskrit).
    """
    cont = X.drop(columns=[c for c in exclude if c in X.columns])
    return cont.std(axis=0).nsmallest(n_drop).index.tolist()


def importance_table(fitted: dict, columns) -> pd.DataFrame:
    imp = pd.DataFrame({"features": list(columns)})
    for name, m in fitted.items():
        imp[name] = m.feature_importances_
    return imp


def ensemble_selection(imp: pd.DataFrame, top_n: int) -> list[str]:
    chosen: list[str] = []
    for name in [c for c in imp.columns if c != "features"]:
        chosen += imp.nlargest(top_n, name)["features"].tolist()
    return list(dict.fromkeys(chosen))  # unik, urutan terjaga


def correlation_drop(X: pd.DataFrame, threshold: float) -> list[str]:
    """Buang satu fitur dari setiap pasangan dengan |korelasi| > threshold."""
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > threshold).any()]


# --------------------------------------------------------------------------
# 5. Plots
# --------------------------------------------------------------------------
def plot_bar(df: pd.DataFrame, title: str, path: Path):
    ax = df.plot.bar(x="model", y="accuracy", legend=False, figsize=(7, 4.5),
                     colormap="viridis", grid=True, title=title)
    ax.set_ylim(max(0.0, df["accuracy"].min() - 0.05), 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_importance(imp: pd.DataFrame, path: Path):
    ax = imp.set_index("features").plot.bar(figsize=(14, 5), grid=True,
                                            title="Feature importance per model")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_corr(X: pd.DataFrame, path: Path):
    plt.figure(figsize=(11, 9))
    sns.heatmap(X.corr(), cmap="viridis", vmin=-1, vmax=1, square=True,
                linewidths=0.1, annot=len(X.columns) <= 25, fmt=".2f",
                annot_kws={"size": 6})
    plt.title("Korelasi fitur terpilih (data latih)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(model, X, y, labels, title, path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=labels,
                                          ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/Train_data.csv")
    ap.add_argument("--test", default="data/test_data.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-low-std", type=int, default=9,
                    help="jumlah fitur std terkecil yang dibuang (Eksperimen B)")
    ap.add_argument("--top-n", type=int, default=12,
                    help="top-N fitur per model ensemble")
    ap.add_argument("--corr-threshold", type=float, default=0.9)
    ap.add_argument("--fast", action="store_true",
                    help="mode cepat (model lebih kecil) untuk uji coba")
    ap.add_argument("--stage", default="all", choices=["all", "A", "B", "C", "final"],
                    help="jalankan satu tahap saja (state disimpan di results/_state.joblib); "
                         "urutan: A -> B -> C -> final. Default: semua tahap sekaligus")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "_state.joblib"
    run = lambda st: args.stage in ("all", st)

    df_train, df_test = load_data(args.train, args.test)
    Xtr, Xte, ytr, yte, le, const_cols, cat_cols = preprocess(df_train, df_test)
    labels = list(le.classes_)

    if args.stage in ("all", "A"):
        print(f"Train: {df_train.shape}  Test: {df_test.shape}")
        print("Distribusi kelas (train):\n", df_train[TARGET].value_counts(), "\n")
        print(f"Kolom kategorikal di-encode : {cat_cols}")
        print(f"Fitur konstan dibuang       : {const_cols}\n")
        st = {"results": [], "imp": None, "fitted_C": {},
              "info": {"labels": labels, "constant_dropped": const_cols,
                       "categorical_encoded": cat_cols,
                       "n_train": int(len(Xtr)), "n_test": int(len(Xte))}}
    else:
        st = joblib.load(state_path)
    results, info = st["results"], st["info"]

    # ---------------- A. baseline: semua fitur ----------------
    if run("A"):
        evaluate("LogisticReg", make_baseline(), Xtr, ytr, Xte, yte, "A_all_features", results)
        fitted_A = {}
        for name, model in make_models(args.fast).items():
            fitted_A[name], _ = evaluate(name, model, Xtr, ytr, Xte, yte,
                                         "A_all_features", results)
        st["imp"] = importance_table(fitted_A, Xtr.columns)
        st["imp"].to_csv(out / "feature_importance.csv", index=False)
        plot_importance(st["imp"], out / "feature_importance.png")

    # ---------------- B. buang fitur std kecil ----------------
    if run("B"):
        discrete = ["protocol_type", "service", "flag", "land", "logged_in",
                    "su_attempted", "is_host_login", "is_guest_login"]
        std_drop = low_std_features(Xtr, args.n_low_std, discrete)
        info["low_std_dropped"] = std_drop
        print(f"\nFitur std terkecil dibuang: {std_drop}\n")
        XtrB, XteB = Xtr.drop(columns=std_drop), Xte.drop(columns=std_drop)
        for name, model in make_models(args.fast).items():
            evaluate(name, model, XtrB, ytr, XteB, yte, "B_low_std_dropped", results)

    # ---------------- seleksi ensemble + C ----------------
    if run("C"):
        selected = ensemble_selection(st["imp"], args.top_n)
        info["ensemble_selected"] = selected
        print(f"\nFitur terpilih ensemble ({len(selected)}): {selected}")
        corr_drop = correlation_drop(Xtr[selected], args.corr_threshold)
        info["correlation_dropped"] = corr_drop
        final_cols = [c for c in selected if c not in corr_drop]
        info["final_features"] = final_cols
        print(f"Fitur berkorelasi tinggi dibuang: {corr_drop}")
        print(f"Fitur final ({len(final_cols)}): {final_cols}\n")
        plot_corr(Xtr[selected], out / "correlation_heatmap.png")

        XtrC, XteC = Xtr[final_cols], Xte[final_cols]
        fitted_C = st["fitted_C"]
        fitted_C["LogisticReg"], _ = evaluate("LogisticReg", make_baseline(), XtrC, ytr, XteC,
                                              yte, "C_final", results)
        for name, model in make_models(args.fast).items():
            fitted_C[name], _ = evaluate(name, model, XtrC, ytr, XteC, yte, "C_final", results)
        fitted_C["MLP"], _ = evaluate("MLP", make_mlp(args.fast), XtrC, ytr, XteC, yte,
                                      "C_final", results)

    # ---------------- simpan hasil ----------------
    if run("final"):
        res = pd.DataFrame(results)
        res.to_csv(out / "metrics.csv", index=False)
        pivot = res.pivot(index="model", columns="stage", values="accuracy")
        print("\nAkurasi per tahap:\n", pivot.round(4))
        for stage, title in [("A_all_features", "Tahap A - semua fitur"),
                             ("B_low_std_dropped", "Tahap B - buang std kecil"),
                             ("C_final", "Tahap C - model final")]:
            plot_bar(res[res.stage == stage], title, out / f"accuracy_{stage}.png")
        final = res[res.stage == "C_final"]
        best = final.loc[final.accuracy.idxmax(), "model"]
        fastest_good = final[final.accuracy >= final.accuracy.max() - 0.01] \
            .sort_values("fit_time_s").iloc[0]["model"]
        info["best_model_final"] = best
        info["fastest_within_1pct_of_best"] = fastest_good
        final_cols = info["final_features"]
        plot_confusion(st["fitted_C"][best], Xte[final_cols], yte, labels,
                       f"Confusion matrix - {best} (final)",
                       out / "confusion_matrix_best.png")
        # metrik per kelas untuk semua model tahap C + distribusi kelas
        from sklearn.metrics import precision_recall_fscore_support
        rows = []
        for name, mdl in st["fitted_C"].items():
            pr, rc, f1, sup = precision_recall_fscore_support(
                yte, mdl.predict(Xte[final_cols]), labels=range(len(labels)), zero_division=0)
            for i, lab in enumerate(labels):
                rows.append({"model": name, "class": lab, "precision": pr[i],
                             "recall": rc[i], "f1": f1[i], "support": int(sup[i])})
        pd.DataFrame(rows).to_csv(out / "per_class_metrics.csv", index=False)
        dist = pd.concat([df_train[TARGET].value_counts().rename("train"),
                          df_test[TARGET].value_counts().rename("test")], axis=1).fillna(0)
        dist["train_pct"] = dist["train"] / dist["train"].sum() * 100
        dist["test_pct"] = dist["test"] / dist["test"].sum() * 100
        dist.round(3).to_csv(out / "class_distribution.csv")
        with open(out / "run_info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        print(f"\nModel akurasi tertinggi (final): {best}")
        print(f"Model tercepat dgn akurasi <=1% dari terbaik: {fastest_good}")
        print(f"Semua keluaran disimpan di: {out.resolve()}")

    if args.stage in ("A", "B", "C"):
        joblib.dump(st, state_path)


if __name__ == "__main__":
    main()
