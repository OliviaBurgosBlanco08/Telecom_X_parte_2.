# 📊 Telecom X – Parte 2: Predicción de Cancelación (Churn)

## 🎯 Propósito del Proyecto
Este proyecto tiene como objetivo **predecir la cancelación de clientes (churn)** en la empresa **Telecom X** a partir de variables relevantes del comportamiento y uso de servicios.  
La meta es construir un **pipeline de Machine Learning** que permita identificar clientes con alta probabilidad de cancelar, facilitando la creación de **estrategias de retención**.

---

## 📂 Estructura del Proyecto
TelecomX_Churn_Prediction/
│── data/
│ └── TelecomX_final_encoded.csv # Datos limpios y tratados (Parte 1)
│
│── notebooks/
│ └── TelecomX_Churn_Prediction.ipynb # Cuaderno principal en Colab
│
│── visuals/
│ ├── churn_distribution.png # Ejemplo: distribución de clientes
│ ├── tenure_vs_churn.png # Ejemplo: boxplot Tenure vs Churn
│ └── features_importance.png # Importancia de variables en RF
│
│── README.md # Documentación del proyecto


---

## 🛠️ Proceso de Preparación de Datos
1. **Carga y limpieza inicial**  
   - Se eliminó `customerID` por no aportar valor al modelo.  
   - Se corrigieron valores faltantes y formatos inconsistentes.

2. **Clasificación de variables**  
   - **Categóricas:** contrato, internet, soporte técnico, métodos de pago, etc.  
   - **Numéricas:** tenure (antigüedad), cargos mensuales, cargos totales.  

3. **Codificación**  
   - Variables categóricas → `pd.get_dummies()` (one-hot encoding).  

4. **Balanceo de clases**  
   - Se detectó desbalance (≈ 73% activos vs 27% cancelados).  
   - Se probó **SMOTE** y `class_weight` en algunos modelos.  

5. **Normalización**  
   - Aplicada únicamente para modelos sensibles a la escala (ej. Regresión Logística, KNN).  

6. **División en entrenamiento/prueba**  
   - División estratificada: **70% entrenamiento / 30% prueba**.  

---

## 🤖 Modelos Entrenados
- **Regresión Logística** (con normalización).  
- **Random Forest** (sin normalización).  

Ambos se compararon en términos de **Accuracy, Precisión, Recall, F1 y Matriz de Confusión**.  

---

## 📈 Principales Insights (EDA + Modelos)
- **Clientes con menor tenure (nuevos)** tienen mayor probabilidad de cancelar.  
- **Contratos mensuales** muestran el churn más alto.  
- **Cargos mensuales elevados** combinados con **bajo gasto total** indican riesgo.  
- **Falta de soporte técnico** es un factor crítico.  
- **Random Forest** obtuvo mejor desempeño en Recall, identificando mejor a clientes en riesgo.  

Ejemplo de gráficos:
- Distribución de churn (activos vs cancelados).  
- Boxplot: **Tenure vs Churn**.  
- Scatterplot: **Tenure vs TotalCharges coloreado por churn**.  
- Importancia de variables en **Random Forest**.  

---

## 🚀 Instrucciones de Ejecución
1. Clonar o abrir el proyecto en Google Colab.  
2. Asegurarse de que el archivo de datos esté en la ruta `/content/TelecomX_final_encoded.csv`.  
3. Instalar bibliotecas necesarias (si no están en Colab):  
   ```bash
   pip install scikit-learn imbalanced-learn seaborn matplotlib

