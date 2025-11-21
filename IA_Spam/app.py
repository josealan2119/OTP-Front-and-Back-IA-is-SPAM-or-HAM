# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pathlib
import sqlite3
from datetime import datetime

app = Flask(__name__)
CORS(app)

model = joblib.load(pathlib.Path("model/naive_bayes_spam.joblib"))
vectorizer = joblib.load(pathlib.Path("model/vectorizer.joblib"))

# ---------------------------
# Conexión a SQLite
# ---------------------------
def get_db():
    conn = sqlite3.connect("predicciones.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predicciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT,
            mensaje TEXT,
            etiqueta TEXT,
            fecha TEXT
        );
    """)
    return conn

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json
    mensaje = data.get("mensaje", "")
    email = data.get("email", "")

    if not mensaje:
        return jsonify({"error": "No se proporcionó mensaje"}), 400

    if not email:
        return jsonify({"error": "No se proporcionó email"}), 400

    # ---------------------------
    # Predicción
    # ---------------------------
    mensaje_vectorizado = vectorizer.transform([mensaje])
    pred = model.predict(mensaje_vectorizado)[0]
    etiqueta = "spam" if pred == 1 else "ham"

    # ---------------------------
    # Guardar en SQLite
    # ---------------------------
    conn = get_db()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn.execute(
        "INSERT INTO predicciones (email, mensaje, etiqueta, fecha) VALUES (?, ?, ?, ?)",
        (email, mensaje, etiqueta, fecha)
    )
    conn.commit()
    conn.close()

    return jsonify({"mensaje": mensaje, "etiqueta": etiqueta})

if __name__ == "__main__":
    app.run(port=5000, debug=True)
