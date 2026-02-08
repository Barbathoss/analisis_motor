# 🔧 Predicción de Vida Útil Remanente (RUL) con Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)](https://xgboost.ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Modelo de regresión para estimar la vida útil remanente de motores turbofan, aplicable a mantenimiento predictivo en equipos de minería.

![Predictions vs Actual](reports/figures/predictions_vs_actual.png)

## 📊 Resultados

| Métrica | Valor |
|---------|-------|
| **RMSE** | 19.43 ciclos |
| **MAE** | 14.01 ciclos |
| **R²** | 0.7815 |
| Precisión ±10 ciclos | 82.9% |
| Precisión ±20 ciclos | 97.4% |

## 🎯 Problema

Las fallas no programadas en equipos críticos (camiones mineros, molinos, palas) generan:
- Pérdidas de producción de **$100K-500K por hora**
- Costos de reparación 3-5x mayores que mantenimiento planificado
- Riesgos de seguridad

Este proyecto demuestra cómo usar **Machine Learning** para predecir cuándo fallará un equipo antes de que ocurra.

## 🛠️ Tecnologías

- **Python 3.10+**
- **Pandas** - Manipulación de datos de sensores
- **Scikit-learn** - Preprocesamiento y métricas
- **XGBoost** - Modelo de predicción (ganador)
- **Matplotlib/Seaborn** - Visualizaciones

## 📁 Estructura del Proyecto

```
├── data/               # Dataset NASA C-MAPSS
├── notebooks/          # Análisis exploratorio
├── src/
│   ├── data_loader.py      # Carga de datos
│   ├── preprocessing.py    # Feature engineering
│   ├── models.py           # Random Forest + XGBoost
│   ├── evaluation.py       # Métricas (incl. NASA Score)
│   └── visualization.py    # Gráficos
├── models/             # Modelos entrenados (.pkl)
├── reports/            # Informes y figuras
└── main.py             # Pipeline completo
```

## 🚀 Instalación y Uso

```bash
# Clonar repositorio
git clone https://github.com/TU_USUARIO/rul-prediction.git
cd rul-prediction

# Crear entorno virtual
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar pipeline completo
python main.py
```

## 📈 Metodología

### 1. Dataset
NASA Turbofan Engine Degradation (C-MAPSS FD001):
- 100 motores con datos hasta el fallo
- 21 sensores + 3 configuraciones operativas
- 20,631 muestras de entrenamiento

### 2. Feature Engineering
- Eliminación de 7 sensores con varianza cero
- Rolling statistics (media y std) con ventanas de 5 y 10 ciclos
- Normalización StandardScaler
- **73 features finales**

### 3. Modelo
Comparación XGBoost vs Random Forest:

![Model Comparison](reports/figures/model_comparison.png)

### 4. Features Más Importantes

![Feature Importance](reports/figures/feature_importance.png)

Los sensores de **temperatura** (sensor_4) y **presión** (sensor_11) son los predictores clave.

## 🏭 Aplicación en Minería

Este modelo es adaptable a:

| Equipo | Sensores Equivalentes |
|--------|----------------------|
| Camiones CAT 797 | VIMS (temp aceite, presión, RPM) |
| Palas P&H | LINCS (corriente, hidráulica) |
| Molinos SAG | PI System (vibración, carga) |

## 📄 Licencia

MIT License - Libre para uso comercial y educativo.

## 👤 Autor

**[Alex Quispe]**
- LinkedIn: [https://www.linkedin.com/in/alex-quispe-torres/](https://www.linkedin.com/in/alex-quispe-torres/)
- Email: alexqtorre@email.com
- GitHub: [https://github.com/Barbathoss](https://github.com/Barbathoss)
---
⭐ Si este proyecto te fue útil, ¡dale una estrella!
