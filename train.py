"""Ön işleme, üç kayıp fonksiyonu deneyi, değerlendirme ve en iyi modelin kaydı."""

import contextlib
import io
import json
import sys
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import (
    CONFIG_PATH, DATASET_PATH, EXCLUDED_COLUMNS, FEATURES, MODEL_PATH, NORMAL_RANGES, OUTPUT_DIR,
    PLOT_DIR, RESULTS_PATH, SCALER_PATH, SCENARIO_PATH, SEED, reconstruction_error,
)

import keras  # common.py arka ucu seçtikten sonra yüklenmelidir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0
THRESHOLD_PERCENTILE = 95
LAYER_SIZES = [len(FEATURES), 64, 32, 16, 3, 16, 32, 64, len(FEATURES)]

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 10, "legend.frameon": False,
})


# --------------------------------------------------------------- ön işleme
def prepare_data():
    data = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    assert set(data.columns) == set(FEATURES) | set(EXCLUDED_COLUMNS)
    normal = data[data["Is_Anomaly"] == 0]
    anomaly = data[data["Is_Anomaly"] == 1]

    # Normal kayıtlar: %70 eğitim (1050), %10 doğrulama (150), %20 test (300)
    n = len(normal)
    train, rest = train_test_split(normal, train_size=round(n * 0.70), random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=round(n * 0.10), random_state=SEED)
    test = pd.concat([test_normal, anomaly])

    # Ölçekleyicinin ortalama ve standart sapması yalnızca eğitim verisinden hesaplanır.
    scaler = StandardScaler().fit(train[FEATURES])
    x_train, x_val, x_test = (
        scaler.transform(part[FEATURES]).astype("float32") for part in (train, val, test)
    )
    print("\n== VERİ ÖN İŞLEME ==")
    print("Modelde kullanılan sütunlar:", ", ".join(FEATURES))
    print("Model dışında bırakılan sütunlar:")
    for name, reason in EXCLUDED_COLUMNS.items():
        print(f"  - {name}: {reason}")
    print(f"Eğitim    : {len(train)} normal")
    print(f"Doğrulama : {len(val)} normal")
    print(f"Test      : {len(test_normal)} normal + {len(anomaly)} anomali = {len(test)}")
    # Autoencoder girdisini yeniden üretir; bu yüzden hedef, girdinin kendisidir.
    print(f"Eğitim girdisi X: {x_train.shape} | eğitim hedefi y=X: {x_train.shape}")
    print(f"Doğrulama girdisi X: {x_val.shape} | doğrulama hedefi y=X: {x_val.shape}")
    return scaler, x_train, x_val, x_test, test


# ------------------------------------------------------------------ mimari
def build_autoencoder():
    n = len(FEATURES)
    return keras.Sequential([
        keras.layers.Input(shape=(n,), name="giris"),
        keras.layers.Dense(64, activation="relu", name="encoder_64"),
        keras.layers.Dense(32, activation="relu", name="encoder_32"),
        keras.layers.Dense(16, activation="relu", name="encoder_16"),
        keras.layers.Dense(3, activation="linear", name="bottleneck_3"),
        keras.layers.Dense(16, activation="relu", name="decoder_16"),
        keras.layers.Dense(32, activation="relu", name="decoder_32"),
        keras.layers.Dense(64, activation="relu", name="decoder_64"),
        # Standartlaştırılmış değerler negatif de olabildiği için çıkış doğrusaldır.
        keras.layers.Dense(n, activation="linear", name="cikis"),
    ], name="autoencoder")


def verify_parameters(model):
    print("\n== PARAMETRE HESABI: (girdi x nöron) + bias ==")
    total = 0
    for inputs, units in zip(LAYER_SIZES, LAYER_SIZES[1:]):
        count = inputs * units + units
        total += count
        print(f"{inputs:>3} x {units:<3} + {units:<3} = {count}")
    print(f"Toplam (elle)  : {total}")
    print(f"Toplam (Keras) : {model.count_params()}")
    assert total == model.count_params()
    lines = []
    model.summary(print_fn=lambda text, **_: lines.append(text), line_length=80)
    summary = "\n".join(lines)
    print(summary)
    (OUTPUT_DIR / "model_summary.txt").write_text(summary, encoding="utf-8")
    return total


# ----------------------------------------------------------------- deneyler
def compile_model(model, loss):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss)


def run_experiment(name, loss_name, loss, initial_weights, x_train, x_val, x_test, y_test):
    model = build_autoencoder()
    model.set_weights(initial_weights)
    compile_model(model, loss)
    keras.utils.set_random_seed(SEED)  # üç modelde de aynı karıştırma sırası

    start = time.perf_counter()
    history = model.fit(
        x_train, x_train, validation_data=(x_val, x_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0,
    ).history
    seconds = time.perf_counter() - start

    val_errors = reconstruction_error(model, x_val)
    threshold = float(np.percentile(val_errors, THRESHOLD_PERCENTILE))  # test verisi kullanılmaz
    test_errors = reconstruction_error(model, x_test)
    predicted = (test_errors > threshold).astype(int)
    absolute = np.abs(x_test - np.asarray(model.predict(x_test, batch_size=256, verbose=0)))
    normal = y_test == 0

    row = {
        "Model": name,
        "Loss": loss_name,
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted),
        "F1_Score": f1_score(y_test, predicted),
        "Test_MSE": float(test_errors.mean()),
        "Test_MAE": float(absolute.mean()),
        "Test_Normal_MSE": float(test_errors[normal].mean()),
        "Test_Normal_MAE": float(absolute[normal].mean()),
        "Validation_MSE": float(val_errors.mean()),
        "Final_Train_Loss": history["loss"][-1],
        "Final_Validation_Loss": history["val_loss"][-1],
        "Training_Time_s": seconds,
        "Threshold": threshold,
    }
    print(f"{name} ({loss_name}): süre {seconds:.2f} s, eğitim kaybı {history['loss'][-1]:.5f}, "
          f"doğrulama kaybı {history['val_loss'][-1]:.5f}, eşik {threshold:.5f}")
    return {
        "row": row, "model": model, "history": history, "val_errors": val_errors,
        "test_errors": test_errors, "predicted": predicted, "threshold": threshold,
        "cm": confusion_matrix(y_test, predicted),
    }


# ---------------------------------------------------------------- grafikler
def title_of(result):
    return f"{result['row']['Model']} ({result['row']['Loss']})"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / name, dpi=130)
    plt.close(fig)


def plot_losses(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    epochs = range(1, EPOCHS + 1)
    for ax, result in zip(axes, results):
        ax.plot(epochs, result["history"]["loss"], color=BLUE, lw=2, label="Eğitim")
        ax.plot(epochs, result["history"]["val_loss"], color=ORANGE, lw=2, ls="--", label="Doğrulama")
        ax.set(title=title_of(result), xlabel="Epoch", ylabel="Kayıp")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ax.legend()
    fig.suptitle("Eğitim ve doğrulama kaybı (her model kendi kayıp biriminde)", color=INK)
    save(fig, "loss_curves.png")


def plot_confusion(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    labels = ["Normal", "Anomali"]
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#0e3d7e"])
    for ax, result in zip(axes, results):
        cm = result["cm"]
        ax.imshow(cm, cmap=blues)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, value, ha="center", va="center", fontsize=18,
                    color="white" if value > cm.max() / 2 else INK)
        ax.set(title=title_of(result), xlabel="Tahmin", ylabel="Gerçek",
               xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle("Confusion Matrix (test kümesi)", color=INK)
    save(fig, "confusion_matrices.png")


def plot_errors(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, result in zip(axes, results):
        errors = result["test_errors"]
        bins = np.geomspace(errors.min(), errors.max(), 35)
        ax.hist(errors[y_test == 0], bins=bins, color=BLUE, alpha=0.65, label="Normal")
        ax.hist(errors[y_test == 1], bins=bins, color=ORANGE, alpha=0.65, label="Anomali")
        ax.axvline(result["threshold"], color=INK, lw=1.5, ls="--", label=f"Eşik = {result['threshold']:.4f}")
        ax.set_xscale("log")
        ax.set(title=title_of(result), xlabel="Yeniden oluşturma hatası (MSE, log ölçek)")
        ax.grid(axis="y")
        ax.legend(loc="upper right")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.3)
    axes[0].set_ylabel("Kayıt sayısı")
    fig.suptitle("Test kayıtlarının yeniden oluşturma hatası", color=INK)
    save(fig, "error_distributions.png")


def plot_metrics(table):
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.25
    for i, (color, row) in enumerate(zip((BLUE, ORANGE, AQUA), table.to_dict("records"))):
        x = np.arange(len(metrics)) + (i - 1) * (width + 0.02)
        values = [row[m] for m in metrics]
        ax.bar(x, values, width, color=color, label=f"{row['Model']} ({row['Loss']})")
        for xi, value in zip(x, values):
            ax.text(xi, value + 0.01, f"{value:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(metrics)), ["Accuracy", "Precision", "Recall", "F1-Score"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Değer")
    ax.set_title("Üç modelin anomali tespit başarısı (test kümesi)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save(fig, "metric_comparison.png")


# ---------------------------------------------------------------- ana akış
class Tee(io.TextIOBase):
    """Çıktıyı hem ekrana hem de training_log.txt dosyasına yazar."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def run():
    print(f"Keras {keras.__version__}, arka uç: {keras.backend.backend()}")
    scaler, x_train, x_val, x_test, test = prepare_data()
    y_test = test["Is_Anomaly"].to_numpy()

    keras.utils.set_random_seed(SEED)
    base = build_autoencoder()
    initial_weights = base.get_weights()
    total_params = verify_parameters(base)

    # Isınma: arka ucun tek seferlik başlatma süresi Model A'nın süresine yazılmasın.
    warmup = build_autoencoder()
    compile_model(warmup, "mse")
    warmup.fit(x_train, x_train, epochs=1, batch_size=BATCH_SIZE, verbose=0)

    print(f"\n== DENEYLER == Adam, lr={LEARNING_RATE}, epoch={EPOCHS}, batch={BATCH_SIZE}, "
          f"Huber delta={HUBER_DELTA}")
    experiments = [
        ("Model A", "MSE", keras.losses.MeanSquaredError()),
        ("Model B", "MAE", keras.losses.MeanAbsoluteError()),
        ("Model C", "Huber", keras.losses.Huber(delta=HUBER_DELTA)),
    ]
    results = [
        run_experiment(name, loss_name, loss, initial_weights, x_train, x_val, x_test, y_test)
        for name, loss_name, loss in experiments
    ]
    steps = int(np.ceil(len(x_train) / BATCH_SIZE))
    iterations = steps * EPOCHS
    for result in results:
        assert int(result["model"].optimizer.iterations) == iterations
    print(f"İterasyon: ceil({len(x_train)}/{BATCH_SIZE}) = {steps} adım x {EPOCHS} epoch = {iterations}; "
          f"üç model toplamı = {iterations * 3}")

    table = pd.DataFrame([result["row"] for result in results])
    table.round(6).to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
    print("\n== KARŞILAŞTIRMA ==")
    print(table.round(4).set_index("Model").T.to_string())
    for result in results:
        print(f"\n{title_of(result)} Confusion Matrix [satır: gerçek, sütun: tahmin]\n{result['cm']}")

    pd.concat([
        pd.DataFrame({
            "Model": r["row"]["Model"], "Epoch": range(1, EPOCHS + 1),
            "Train_Loss": r["history"]["loss"], "Validation_Loss": r["history"]["val_loss"],
        }) for r in results
    ]).round(6).to_csv(OUTPUT_DIR / "training_history.csv", index=False, encoding="utf-8-sig")

    # Seçim ölçütü test başarısı değil, doğrulama kümesindeki ortak MSE hatasıdır.
    best = min(results, key=lambda r: r["row"]["Validation_MSE"])
    print(f"\nSeçilen model: {title_of(best)}, doğrulama MSE = {best['row']['Validation_MSE']:.6f}")

    # Senaryo bazında yakalama oranı ve eşik duyarlılığı yalnızca raporlama içindir.
    scenarios = pd.read_csv(SCENARIO_PATH, encoding="utf-8-sig").set_index("Record_ID")["Scenario"]
    test_scenarios = test["Record_ID"].map(scenarios).to_numpy()
    detection = pd.DataFrame({title_of(r): r["predicted"] for r in results}).groupby(test_scenarios).mean()
    detection.index.name = "Scenario"
    detection.round(4).to_csv(OUTPUT_DIR / "scenario_detection.csv", encoding="utf-8-sig")
    print("\nAnomali olarak işaretlenme oranı (Normal satırı yanlış alarm oranıdır):")
    print(detection.round(3).to_string())

    limits = [(f"{p}. yüzdelik", float(np.percentile(best["val_errors"], p))) for p in (80, 90, 95, 99, 100)]
    limits += [(f"Eşik x {k}", best["threshold"] * k) for k in (2, 5, 10, 50, 100)]
    rows = []
    for label, limit in limits:
        predicted = (best["test_errors"] > limit).astype(int)
        _, fp, fn, _ = confusion_matrix(y_test, predicted).ravel()
        rows.append({"Setting": label, "Threshold": limit, "False_Positive": fp, "False_Negative": fn,
                     "Precision": precision_score(y_test, predicted, zero_division=0),
                     "Recall": recall_score(y_test, predicted)})
    sensitivity = pd.DataFrame(rows).round(4)
    sensitivity.to_csv(OUTPUT_DIR / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("\nSeçilen modelde eşik duyarlılığı:")
    print(sensitivity.to_string(index=False))

    plot_losses(results)
    plot_confusion(results)
    plot_errors(results, y_test)
    plot_metrics(table)

    # Kaydetme, yeniden yükleme ve karşılaştırma
    best["model"].save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    config = {
        "model_name": best["row"]["Model"],
        "loss": best["row"]["Loss"],
        "threshold": best["threshold"],
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "error_metric": "Ölçeklenmiş özelliklerde kayıt başına ortalama kare hata (MSE)",
        "features": FEATURES,
        "normal_ranges": NORMAL_RANGES,
        "huber_delta": HUBER_DELTA,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "total_parameters": total_params,
    }
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.DataFrame({
        "Record_ID": test["Record_ID"].to_numpy(), "Is_Anomaly": y_test,
        "Reconstruction_Error": best["test_errors"], "Prediction": best["predicted"],
    }).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    reloaded_errors = reconstruction_error(keras.models.load_model(MODEL_PATH), x_test)
    reloaded_threshold = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["threshold"]
    difference = float(np.abs(reloaded_errors - best["test_errors"]).max())
    same = np.array_equal(reloaded_errors > reloaded_threshold, best["predicted"].astype(bool))
    print("\n== KAYDETME VE YENİDEN YÜKLEME ==")
    print(f"En büyük hata farkı: {difference:.2e} | {len(x_test)} tahminin tamamı aynı: {'Evet' if same else 'Hayır'}")
    assert same and np.allclose(reloaded_errors, best["test_errors"], atol=1e-6)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / "training_log.txt", "w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            run()


if __name__ == "__main__":
    main()
