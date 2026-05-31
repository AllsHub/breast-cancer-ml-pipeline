import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import mlflow
import mlflow.sklearn

# -------------------------------------------------------------------------
# KODE MODELLING.PY
# Kriteria:
# 1. Melatih model Scikit-Learn.
# 2. MLflow Tracking disimpan LOKAL (tanpa DagsHub).
# 3. Tanpa Hyperparameter Tuning (Parameter Statis).
# 4. Menggunakan autolog (bukan manual logging).
# -------------------------------------------------------------------------

def main():
    # 1. Set Experiment Name (Lokal)
    mlflow.set_experiment("Breast Cancer - Local Basic")
    
    # 2. Aktifkan Autolog
    # Ini akan otomatis log: params, metrics, dan model artifact.
    mlflow.sklearn.autolog()

    with mlflow.start_run():
        # -------------------------------------------------------------------------
        # Load Data
        # -------------------------------------------------------------------------
        csv_filename = 'breastcancer_preprocessing.csv' 
        
        if not os.path.exists(csv_filename):
            print("Error: File CSV tidak ditemukan. Pastikan preprocessing sudah dijalankan.")
            return
        
        print(f"Membaca data dari file: {csv_filename}")
        df = pd.read_csv(csv_filename)
        
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # -------------------------------------------------------------------------
        # Modelling (Tanpa Tuning)
        # -------------------------------------------------------------------------
        # Menggunakan parameter statis
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        
        print("Melatih model secara lokal dengan Autolog...")
        
        # - Hyperparameters (n_estimators, criterion, dll)
        # - Metrics training
        # - Model binary (model.pkl)
        clf.fit(X_train, y_train)
        
        # -------------------------------------------------------------------------
        # Evaluasi Tambahan (Artifact Visual)
        # -------------------------------------------------------------------------
        
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix (Local) - Acc: {acc:.2f}')
        plt.tight_layout()
        
        # Simpan dan log artifact gambar
        plt.savefig("confusion_matrix_local.png")
        mlflow.log_artifact("confusion_matrix_local.png")
        os.remove("confusion_matrix_local.png")
        
        print(f"Training Lokal Selesai. Akurasi Test: {acc}")
        print("Cek hasil di folder 'mlruns' lokal dengan perintah: mlflow ui")

if __name__ == "__main__":
    main()