from utils import *
from model import *

list_folder_data = [
                    'data/1SP SPX, 1D.csv', 
                    'data/2INDEX NKY, 1D.csv', 
                    'data/3BIST XU100, 1D.csv', 
                    'data/4KRX KOSPI, 1D.csv', 
                    'data/5XETR_DLY DAX, 1D.csv', 
                    'data/6TVC UKX, 1D.csv'
                    ]

deep_drivers_dict = {
    "ANNR": (ann_regression_driver, False),
    "LSTM": (lstm_driver, True),
    "BiLSTM": (bilstm_driver, True),
    "TCN": (tcn_driver, True),
    "GRU": (gru_driver, True),
    "LSTM_ATT": (lstm_attention_driver, True),
    "LSTM_BAH": (lstm_bahdanau_attention_driver, True),
    "TCN_ATT": (tcn_attention_driver, True),
}

deep_classifiers_dict = {
    "ANNC": (ann_classifier_driver, False),
    "MLP": (deep_mlp_classifier_driver, False),
    "GRU_ATT": (gru_attention_classifier_driver, True),
    "CNN_ATT": (cnn_attention_classifier_driver, True),
    "BiLSTM_ATT": (bilstm_attention_classifier_driver, True),
    "Transformer": (transformer_classifier_driver, True),
    "ResNet1D": (resnet1d_classifier_driver, True),
}

# for data_dir in list_folder_data:
#     for name, (deep_driver, reshape) in deep_drivers_dict.items():
#         CompareRegressionModel(data_dir, deep_driver, name, reshape)

# for data_dir in list_folder_data:
#     for name, (driver, reshape) in deep_classifiers_dict.items():
#         CompareClassifierModel(data_dir, driver, name, reshape)


ensemble_drivers_dict = {
    "XGB": xgboost_classifier_driver,
    "RF": rf_classifier_driver,
    "LGBM": lightgbm_classifier_driver,
    "CB": catboost_classifier_driver,
}

# for data_dir in list_folder_data:
#     for ensemble_driver, name in ensemble_drivers:
#         TestEnsembleModel(data_dir, ensemble_driver, name)

list_model_driver = [
                    # (["LSTM_BAH", "ANNR", "TCN_ATT"], "XGB"),
                    # (["LSTM_ATT", "ANNR", "TCN_ATT"], "RF"),
                    # (["TCN_ATT", "ANNR", "TCN"], "CB"),
                    # (["LSTM_ATT", "ANNR", "TCN"], "CB"),
                    # (["LSTM_ATT", "ANNR", "TCN"], "XGB"),
                    # (["LSTM_ATT", "ANNR", "TCN"], "LGBM"),
                    # (["LSTM_ATT", "ANNR", "TCN"], "RF"),
                    # (["BiLSTM", "ANNR", "TCN"], "RF"),
                    # (["LSTM", "TCN", "ANNR"], "RF"),
                    ]


# for data in list_folder_data:
#     model = OriginalModel(DATA_DIR=data, decomposition=None, name='ANNRC_RF')
#     model.run()

# for data in list_folder_data:
#     model = OriginalModel(DATA_DIR=data, decomposition=EMD(), name='EMD_ANNRC_RF')
#     model.run()

for data in list_folder_data:
    for deep_name, ensemble_name in list_model_driver:
        name = "EMD"
        driver = []
        reshape = []
        for key in deep_name:
            name = name + f"_{key}"
            dr, rs = deep_drivers_dict[key]
            driver.append(dr)
            reshape.append(rs)

        name += f"_ANNC_{ensemble_name}"
        driver.append(ann_classifier_driver)
        
        model = UpgradedModel(DATA_DIR=data, name=name)
        model.run(model_driver=driver, ensemble_driver=ensemble_drivers_dict[ensemble_name], reshape=reshape)