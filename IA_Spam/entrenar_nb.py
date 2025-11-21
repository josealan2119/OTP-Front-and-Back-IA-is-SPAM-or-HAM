import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from joblib import dump
import pathlib


df = pd.read_csv("./spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]  # mantener solo columnas útiles
df.columns = ['etiqueta', 'mensaje']


conteo_etiquetas = df['etiqueta'].value_counts()
print("Conteo de etiquetas:")
print(conteo_etiquetas)


conteo_etiquetas.plot(kind='bar', color=['green','red'])
plt.title("Conteo de mensajes por tipo")
plt.xlabel("Etiquetas")
plt.ylabel("Número de mensajes")
plt.savefig("conteo_mensajes.png")
plt.show()


X = df['mensaje'].tolist()
y = np.array([1 if label == 'spam' else 0 for label in df['etiqueta']])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=11, stratify=y
)


vectorizer = CountVectorizer(stop_words='english', min_df=1, lowercase=False)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("Vocabulary:")
print(vectorizer.get_feature_names_out())


modelo_nb = MultinomialNB()
modelo_nb.fit(X_train_vectorized, y_train)


y_pred_nb = modelo_nb.predict(X_test_vectorized)
y_pred_proba = modelo_nb.predict_proba(X_test_vectorized)[:, 1]

accuracy = accuracy_score(y_test, y_pred_nb)
precision = precision_score(y_test, y_pred_nb)
recall = recall_score(y_test, y_pred_nb)
f1 = f1_score(y_test, y_pred_nb)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("=====NAIVE BAYES======")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC AUC:   {roc_auc:.4f}")
print(classification_report(y_test, y_pred_nb))


dump(modelo_nb, pathlib.Path('model/naive_bayes_spam.joblib'))
dump(vectorizer, pathlib.Path('model/vectorizer.joblib'))

print("Modelo y vectorizador guardados correctamente.")
