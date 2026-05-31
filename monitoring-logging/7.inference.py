from flask import Flask, request, jsonify
from prometheus_client import make_wsgi_app
from werkzeug.middleware.dispatcher import DispatcherMiddleware
import time
import pandas as pd
import mlflow.sklearn
import os
import random

# Import metrik dari file exporter
import prometheus_exporter as pe 

app = Flask(__name__)

# Gabungin Flask sama Prometheus metrics endpoint
app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {
    '/metrics': make_wsgi_app()
})

# ==========================================
# LOAD REAL MODEL
# ==========================================
# Ambil folder 'model_output' hasil extract Docker ke sini
model_path = "./model_output" 

print(f"Sedang meload model dari {model_path}...")
try:
    model = mlflow.sklearn.load_model(model_path)
    print("Model berhasil di-load! Siap serving.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Pastikan folder 'model_output' ada di direktori ini.")
    exit()

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    
    # [Metrik 3] Requests In Progress
    pe.IN_PROGRESS.inc()
    # [Metrik 1] Request Count
    pe.REQUEST_COUNT.labels(method='POST', endpoint='/predict').inc()
    
    try:
        # Ambil data JSON asli dari request
        json_data = request.json
        
        # Ubah ke DataFrame
        df = pd.DataFrame(json_data)
        
        # ---------------------------------------------------------------
        # LOGIKA PREDIKSI (Real Model)
        # ---------------------------------------------------------------
        prediction_array = model.predict(df)
        prediction = int(prediction_array[0]) # Ambil hasil pertama
        
        # Cek probability
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df)[0][prediction]
        else:
            proba = 1.0 

        # [Metrik 4] Prediction Count
        pe.PREDICTION_COUNT.labels(prediction_class=str(prediction)).inc()
        
        # [Metrik 5] Prediction Value (Probability)
        pe.PREDICTION_VALUE.observe(proba)
        
        # [Metrik 7] CPU Usage (Simulasi Random biar grafik naik turun)
        pe.CPU_USAGE.set(random.uniform(10, 85)) 
        
        # [Metrik 8] Memory Usage (Simulasi Random)
        pe.MEMORY_USAGE.set(random.uniform(200, 800))
        
        # [Metrik 9] Disk I/O (Simulasi Random)
        pe.DISK_IO.set(random.uniform(1, 100))
        
        # [Metrik 10] Active Users (Simulasi Random)
        pe.ACTIVE_USERS.set(random.randint(1, 50))
        
        return jsonify({"prediction": prediction, "probability": proba})
        
    except Exception as e:
        # [Metrik 6] Error Count
        pe.ERROR_COUNT.inc()
        return jsonify({"error": str(e)}), 500
    finally:
        pe.IN_PROGRESS.dec()
        # [Metrik 2] Request Latency
        pe.REQUEST_LATENCY.observe(time.time() - start_time)

if __name__ == '__main__':
    print("Server berjalan di port 5000...")
    app.run(host='0.0.0.0', port=5000)