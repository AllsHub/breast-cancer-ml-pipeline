import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import mlflow
import mlflow.sklearn
import shutil 
from mlflow.models.signature import infer_signature

# MLflow / DagsHub tracking config.
# Provide these via environment variables (locally or as CI secrets) — never hardcode:
#   MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD
# MLflow reads them directly from the environment.

def main():
    mlflow.set_experiment("Breast Cancer Classification - CSV Workflow")
    
    with mlflow.start_run():
        # -------------------------------------------------------------------------
        # 1. Generate & Load Data
        # -------------------------------------------------------------------------
        
        # Ambil file CSV yang sudah dibuat sebelumnya
        csv_filename = 'breastcancer_preprocessing.csv' 
        
        # Cek apakah file ada biar tidak error
        if not os.path.exists(csv_filename):
            print("Error: File CSV tidak ditemukan.")
            return
        
        # Baca file CSV tersebut
        print(f"Membaca data dari file: {csv_filename}")
        df = pd.read_csv(csv_filename)
        
        # Pisahkan X dan y
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # -------------------------------------------------------------------------
        # 2. Hyperparameter Tuning
        # -------------------------------------------------------------------------
        rf = RandomForestClassifier(random_state=42)
        params = {
            'n_estimators': [50, 100],
            'max_depth': [5, 10]
        }
        
        clf = GridSearchCV(rf, params, cv=3, scoring='accuracy')
        clf.fit(X_train, y_train)
        best_model = clf.best_estimator_
        
        # -------------------------------------------------------------------------
        # 3. Evaluasi
        # -------------------------------------------------------------------------
        y_pred = best_model.predict(X_test)
        
        # Hitung semua metrik
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # -------------------------------------------------------------------------
        # 4. Logging ke MLflow
        # -------------------------------------------------------------------------
        mlflow.log_params(clf.best_params_)
        
        # Log Metrics Lengkap (Agar setara Autolog)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        
        mlflow.log_param("data_source", csv_filename)
        mlflow.log_param("n_samples", len(df))
        
        # A. Buat Signature (Agar metadata schema input/output valid)
        signature = infer_signature(X_train, y_pred)

        # B. Simpan model ke folder LOKAL sementara dulu
        # File conda.yaml, MLmodel, dll dibuat di laptop
        local_model_path = "model_temp"
        mlflow.sklearn.save_model(
            best_model, 
            path=local_model_path,
            signature=signature,
            input_example=X_train.iloc[:5]
        )

        # C. Upload folder lokal tersebut ke DagsHub
        # Gunakan log_artifacts (jamak) untuk mengupload SATU FOLDER UTUH
        mlflow.log_artifacts(local_model_path, artifact_path="model")

        # D. Hapus folder sementara di laptop agar bersih
        shutil.rmtree(local_model_path)
        
        # -------------------------------------------------------------------------
        # 5. Artifacts
        # -------------------------------------------------------------------------
        
        # ARTIFACT 1: DATASET
        # Upload data yang dipakai
        mlflow.log_artifact(csv_filename)
        
        # ARTIFACT 2: CONFUSION MATRIX
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        
        # 1. Simpan
        plt.savefig("confusion_matrix.png")
        # 2. Upload ke DagsHub
        mlflow.log_artifact("confusion_matrix.png")
        # 3. Hapus File (gak nyampah)
        os.remove("confusion_matrix.png")
        
        # ARTIFACT 3: FEATURE IMPORTANCE
        feature_imp = pd.DataFrame({
            'feature': X.columns, 
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # 1. Simpan
        feature_imp.to_csv("feature_importance.csv", index=False)
        # 2. Upload
        mlflow.log_artifact("feature_importance.csv")
        # 3. Hapus
        os.remove("feature_importance.csv")
        
        print(f"Training Selesai. Akurasi: {acc}")

if __name__ == "__main__":
    main()