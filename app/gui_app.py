from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Resolve paths dynamically whether launched from project root or app/ folder
BASE_DIR = Path("..") if (Path("../data").exists() or Path("../models").exists()) else Path(".")
MODEL_PATH = BASE_DIR / "models" / "health_risk_pipeline.pkl"
DATA_PATH = (
    BASE_DIR / "data" / "cardio_train.csv"
    if (BASE_DIR / "data" / "cardio_train.csv").exists()
    else BASE_DIR / "cardio_train.csv"
)

FEATURES = [
    "age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure",
    "cholesterol", "gluc", "smoke", "alco", "active"
]


def load_or_train_model():
    """Load serialized pipeline for instant startup, or train from raw data as fallback."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), "Model Status: Loaded pre-trained pipeline (.pkl)"

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Neither 'models/health_risk_pipeline.pkl' nor 'data/cardio_train.csv' was found."
        )

    df = pd.read_csv(DATA_PATH, sep=";")
    df = df.drop(columns=["id"]).drop_duplicates()
    df["age_years"] = (df["age"] / 365.25).round().astype(int)

    df = df[
        df["ap_hi"].between(70, 250)
        & df["ap_lo"].between(40, 150)
        & (df["ap_hi"] > df["ap_lo"])
        & df["height"].between(120, 220)
        & df["weight"].between(35, 200)
    ].copy()

    df["bmi"] = (df["weight"] / ((df["height"] / 100) ** 2)).round(2)
    df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
        )),
    ])
    pipeline.fit(df[FEATURES], df["cardio"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline, "Model Status: Trained & cached pipeline (.pkl)"


def get_bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


class HealthRiskApp:
    def __init__(self, root: tk.Tk, model: Pipeline, status_text: str):
        self.root = root
        self.model = model
        self.root.title("Cardiovascular Health Risk Predictor")
        self.root.geometry("470x590")
        self.root.resizable(False, False)

        style = ttk.Style()
        style.theme_use("clam")

        container = ttk.Frame(root, padding=20)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Cardiovascular Health Risk Assessment",
            font=("Segoe UI", 14, "bold"),
        ).pack(pady=(0, 15))

        form = ttk.Frame(container)
        form.pack(fill="x")

        self.entries = {}
        numeric_fields = [
            ("age_years", "Age (Years):", "45"),
            ("height", "Height (cm):", "170"),
            ("weight", "Weight (kg):", "75"),
            ("ap_hi", "Systolic BP (ap_hi):", "120"),
            ("ap_lo", "Diastolic BP (ap_lo):", "80"),
        ]

        for idx, (key, label, default) in enumerate(numeric_fields):
            ttk.Label(form, text=label, font=("Segoe UI", 10)).grid(row=idx, column=0, sticky="w", pady=5)
            entry = ttk.Entry(form, width=22)
            entry.insert(0, default)
            entry.grid(row=idx, column=1, sticky="e", pady=5, padx=(15, 0))
            self.entries[key] = entry

        self.chol_var = tk.StringVar(value="Normal")
        self.gluc_var = tk.StringVar(value="Normal")
        self.smoke_var = tk.StringVar(value="No")
        self.alco_var = tk.StringVar(value="No")
        self.active_var = tk.StringVar(value="Yes")

        dropdown_fields = [
            ("Cholesterol Level:", self.chol_var, ["Normal", "Above Normal", "Well Above Normal"]),
            ("Glucose Level:", self.gluc_var, ["Normal", "Above Normal", "Well Above Normal"]),
            ("Smoker:", self.smoke_var, ["No", "Yes"]),
            ("Alcohol Intake:", self.alco_var, ["No", "Yes"]),
            ("Physically Active:", self.active_var, ["Yes", "No"]),
        ]

        for offset, (label, var, options) in enumerate(dropdown_fields, start=len(numeric_fields)):
            ttk.Label(form, text=label, font=("Segoe UI", 10)).grid(row=offset, column=0, sticky="w", pady=5)
            combo = ttk.Combobox(form, textvariable=var, values=options, state="readonly", width=19)
            combo.grid(row=offset, column=1, sticky="e", pady=5, padx=(15, 0))

        ttk.Button(
            container, text="Predict Health Risk", command=self.predict
        ).pack(fill="x", pady=16)

        self.metrics_label = ttk.Label(container, text="", font=("Segoe UI", 10))
        self.metrics_label.pack(pady=(0, 6))

        self.result_label = ttk.Label(
            container, text="", font=("Segoe UI", 12, "bold"), wraplength=420, justify="center"
        )
        self.result_label.pack(pady=6)

        ttk.Separator(container, orient="horizontal").pack(fill="x", pady=(14, 6))
        ttk.Label(container, text=status_text, font=("Segoe UI", 8), foreground="#555555").pack(anchor="w")

    def predict(self):
        try:
            age = int(self.entries["age_years"].get())
            height = float(self.entries["height"].get())
            weight = float(self.entries["weight"].get())
            ap_hi = int(self.entries["ap_hi"].get())
            ap_lo = int(self.entries["ap_lo"].get())
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numeric values.")
            return

        if not (18 <= age <= 100 and 120 <= height <= 220 and 35 <= weight <= 200):
            messagebox.showerror("Range Error", "Enter realistic values: Age (18–100), Height (120–220 cm), Weight (35–200 kg).")
            return
        if not (70 <= ap_hi <= 250 and 40 <= ap_lo <= 150 and ap_hi > ap_lo):
            messagebox.showerror("Blood Pressure Error", "Ensure systolic (ap_hi) > diastolic (ap_lo) within valid clinical bounds.")
            return

        level_map = {"Normal": 1, "Above Normal": 2, "Well Above Normal": 3}
        bmi = round(weight / ((height / 100) ** 2), 2)
        bmi_cat = get_bmi_category(bmi)
        pulse_pressure = ap_hi - ap_lo

        input_df = pd.DataFrame([{
            "age_years": age,
            "bmi": bmi,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "pulse_pressure": pulse_pressure,
            "cholesterol": level_map[self.chol_var.get()],
            "gluc": level_map[self.gluc_var.get()],
            "smoke": 1 if self.smoke_var.get() == "Yes" else 0,
            "alco": 1 if self.alco_var.get() == "Yes" else 0,
            "active": 1 if self.active_var.get() == "Yes" else 0,
        }])[FEATURES]

        prob = self.model.predict_proba(input_df)[0][1] * 100
        self.metrics_label.config(
            text=f"BMI: {bmi} ({bmi_cat})   |   Pulse Pressure: {pulse_pressure} mmHg"
        )

        if prob >= 50:
            self.result_label.config(
                text=f"High Risk ({prob:.1f}%)\nElevated cardiovascular risk indicators detected.",
                foreground="#c0392b",
            )
        else:
            self.result_label.config(
                text=f"Low Risk ({prob:.1f}%)\nIndicators fall within the lower-risk profile.",
                foreground="#27ae60",
            )


if __name__ == "__main__":
    try:
        trained_pipeline, model_status = load_or_train_model()
    except FileNotFoundError as err:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Missing Files", str(err))
        raise SystemExit

    root = tk.Tk()
    HealthRiskApp(root, trained_pipeline, model_status)
    root.mainloop()