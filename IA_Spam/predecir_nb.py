from joblib import load

# Cargar modelo y vectorizador
modelo_nb = load('model/naive_bayes_spam.joblib')
vectorizer = load('model/vectorizer.joblib')

def predecir(texto):
    texto_vectorizado = vectorizer.transform([texto])
    prediccion = modelo_nb.predict(texto_vectorizado)
    return "spam" if prediccion[0] == 1 else "ham"

# Ejemplo de uso
if __name__ == "__main__":
    mensaje = input("Escribe un mensaje para clasificar: ")
    resultado = predecir(mensaje)
    print(f"El mensaje es: {resultado}")
