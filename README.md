# Causal and Multi-scale Interpretability in Stock Forecasting with Frequency-aware Model Decomposition

This repository contains the official implementation of our research paper:

**"Causal and Multi-scale Interpretability in Stock Forecasting with Frequency-aware Model Decomposition"**

## 📑 Paper Abstract
Understanding the decision-making process of deep learning models is essential for deploying stock forecasting systems in real-world financial environments. This project proposes a novel framework that enhances both forecasting accuracy and interpretability by leveraging frequency-domain decomposition methods and causal explanation techniques.

**Key Components:**
- **Empirical Mode Decomposition (EMD)** and **Hilbert-based frequency analysis** to decompose historical stock price signals into Intrinsic Mode Functions (IMFs).
- Temporal grouping into **short-term, mid-term, and long-term components** based on frequency characteristics.
- Model selection among various deep learning architectures:
  - LSTM, TCN, LSTM-Attention, TCN-Attention, etc.
- Explanation via **SHAP-based feature attribution** and our proposed **Layered Explainability Graph (LEG)** to visualize feature influences over temporal scales.

**Highlights:**
- Consistent causal patterns identified across different time scales.
- Transition of dominant features from high-frequency technical signals to long-term macroeconomic indicators.
- Bridging multi-scale temporal modeling and interpretable AI for stock forecasting.

## 🚀 Features
- Multi-scale signal decomposition via EMD
- Deep learning-based forecasting with architecture optimization
- Causal interpretability with SHAP
- Novel LEG visualization tool for time-scale explainability

## 📊 Dataset
We evaluate the framework on multiple **financial indices** datasets (you can replace with your own datasets).

## 🛠️ Installation
```bash
git clone https://github.com/hatradev/causal-multiscale-stock-forecasting.git
cd causal-multiscale-stock-forecasting
pip install -r requirements.txt
````

## 📂 Project Structure

```
├── data/                 # Raw financial datasets
├── model.py              # Hybrid model architectures
├── utils.py              # Helper functions (decomposition, evaluation, etc.)
├── main.py               # Python file for experiments
├── requirements.txt      # Python dependencies
└── README.md             # Project overview (this file)
```

<!--
## 📄 Citation

 If you find this project useful, please cite our paper:

```bibtex
@inproceedings{your_paper,
  title={Causal and Multi-scale Interpretability in Stock Forecasting with Frequency-aware Model Decomposition},
  author={Your Authors},
  year={2025},
}
``` -->

<!-- ## 📝 License

This project is released under the MIT License.

--- -->

---

## 🙌 Acknowledgments

This project uses open-source tools including:

* **EMD-signal** (for signal decomposition via EMD and Hilbert Transform)
* **TensorFlow** and **Keras** (for deep learning models)
* **SHAP** and **LIME** (for model interpretability and explainability)
* **NumPy**, **Pandas**, **SciPy**, **scikit-learn**, and **Joblib** (for data processing, scientific computing, and machine learning utilities)
* **Matplotlib** and related libraries (for data visualization)
* **XGBoost**, **LightGBM**, and **CatBoost** (for ensemble learning and boosting methods)
* **IPython** (for interactive development)

We appreciate the open-source community for providing these invaluable tools.

---

## ✨ Keywords

Stock Forecasting · Causal Explanation · Layered Explainability Graph (LEG) · Deep Learning · SHAP · EMD

---
