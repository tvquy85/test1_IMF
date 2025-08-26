import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import joblib
from PyEMD import EMD
from scipy.ndimage import shift
from scipy.signal import hilbert
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, roc_auc_score, pairwise_distances
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from keras import backend as K

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, losses, backend as K
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.saving import load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout, Embedding, Bidirectional, Flatten, GRU, Input, Lambda, Multiply, Activation, BatchNormalization, Conv1D, Add, SpatialDropout1D, MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
from tensorflow.keras.losses import Huber

from lime import lime_tabular
import shap

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import csv
import os

## Global variables
# Global lag value for IMFs
LAG = 14

# Global variables related to ANN parameters
BATCH_SIZE = 30
EPOCHS = 50
NUM_NODES = 100 # Number of nodes at each layer
NUM_UNITS = 100

# Global variables related to random forest -RF- parameters
NUM_ESTIMATORS = 250
RANDOM_STATE = 190
MAX_DEPTH = 37

DELTA = 0.0001

KERNEL_SIZE = 3
DILATIONS = (1, 2, 4, 8)
NB_STACKS = 1
DROPOUT_RATE = 0.1
NUM_FILTERS = 64
TCN_ACTIVATION = 'relu'
USE_SPATIAL_DROPOUT = True
ATTENTION_UNITS = 32
LSTM_UNITS = 50

EPSILON=1e-6
NUM_HEADS=4
KEY_DIM=64

OUTPUT_PATH = "output/"

## Data preperation functions
def read_x(data_dir, header='close', test_data=False, training_data_percentage=0.70):
    # read from file and drop na
    dataset = pd.read_csv(data_dir)
    dataset = dataset[[header]]
    dataset = dataset.dropna()
    if (test_data is True):
        # assign train data
        dataset_train = dataset[0:int(len(dataset)*training_data_percentage)]
        training_set = dataset_train.iloc[:, 0:(len(dataset_train.columns))].values
        x_train = training_set[:, (training_set.shape[1]-1)]
        # assign test data
        dataset_test = dataset[int(len(dataset_train)):int(len(dataset))]
        x_test = dataset_test[:, (dataset_test.shape[1]-1)]
        return x_train, x_test
    else:
        # assign whole data
        dataset_whole = dataset[0:int(len(dataset))]
        whole_set = dataset_whole.iloc[:, 0:(len(dataset_whole.columns))].values
        whole_x = whole_set[:, (whole_set.shape[1]-1)]
        return whole_x

def read_and_scale_x(data_dir, header='close', test_data=False, training_data_percentage=0.70):
    # read from file and drop na
    dataset = pd.read_csv(data_dir)
    dataset = dataset[[header]]
    dataset = dataset.dropna()
    if (test_data is True):
        # assign train data
        dataset_train = dataset[0:int(len(dataset)*training_data_percentage)]
        training_set = dataset_train.iloc[:, 0:(len(dataset_train.columns))].values
        # scale train data
        sc = MinMaxScaler()
        training_set_scaled = sc.fit_transform(training_set)
        x_train = training_set_scaled[:, (training_set_scaled.shape[1]-1)]
        # assign test data
        dataset_test = dataset[int(len(dataset_train)):int(len(dataset))]
        # scale test data
        sc = MinMaxScaler()
        test_set_scaled = sc.fit_transform(dataset_test)
        x_test = test_set_scaled[:, (test_set_scaled.shape[1]-1)]
        return x_train, x_test
    else:
        # assign whole data
        dataset_whole = dataset[0:int(len(dataset))]
        whole_set = dataset_whole.iloc[:, 0:(len(dataset_whole.columns))].values
        # scale whole data
        sc=MinMaxScaler()
        whole_set_scaled = sc.fit_transform(whole_set)
        whole_x = whole_set_scaled[:, (whole_set_scaled.shape[1]-1)]
        return whole_x

def split_train_validation_test(data, percentages=(0.5, 0.25, 0.25)):
    data = data.dropna()
    l=len(data)
    d = dict()
    if np.isclose(np.sum(percentages), 1.0):
        d['train'] = data.iloc[0:int(l * percentages[0])]
        d['validation'] = data.iloc[int(l * percentages[0]):int(l * np.sum(percentages[:2]))]
        d['test'] = data.iloc[int(l * np.sum(percentages[:2])):]
    else:
        raise ValueError("Sum of percentages provided as a tuple must be equal to 1!")
    return d

def return_data_with_lagged_arrays(array, lag=LAG):
    temp=array
    shape=array.shape[0]
    temp=temp.reshape(shape, -1)
    # concatenate original series with the lagged ones
    for i in range(lag):
        temp_shifted=shift(array, i+1, cval=np.NaN, prefilter=True)
        temp=np.concatenate((temp,temp_shifted.reshape(shape,-1)), axis=1)
    # remove records involving NaNs
    final=temp[LAG:len(temp)]
    return final

def determine_direction(series, after=1):
    direction=[]
    for i in range(len(series)):
        if (i < after):
            direction.append(np.nan)
        elif(series[i]>=series[i-after]):
            direction.append(1)
        else:
            direction.append(0)

    return np.array(direction)

def determine_difference(series, after=1):
    difference=[]
    for i in range(len(series)):
        if (i < after):
            difference.append(np.nan)
        else:
            difference.append(series[i]-series[i-after])
    return np.array(difference)

def determine_label_on_quantile(series, LAG=LAG):
    slope = np.zeros(len(series))
    for i in range(0, len(series)):
        if i < LAG:
            slope[i] = 0
        else:
            time = np.arange(0, LAG)
            y = series[i-LAG:i]
            model = LinearRegression().fit(time.reshape(-1, 1), y)
            slope[i] = model.coef_[0]
    
    threshold = np.percentile(slope, [5, 15, 30, 45, 55, 70, 85, 95])

    label = np.zeros(len(series))

    for i in range(0, len(series)):
        if i < LAG:
            label[i] = 0
        else:
            if slope[i] < threshold[0]:
                label[i] = 0.1
            elif slope[i] < threshold[1]:
                label[i] = 0.2
            elif slope[i] < threshold[2]:
                label[i] = 0.3
            elif slope[i] < threshold[3]:
                label[i] = 0.4
            elif slope[i] < threshold[4]:
                label[i] = 0.5
            elif slope[i] < threshold[5]:
                label[i] = 0.6
            elif slope[i] < threshold[6]:
                label[i] = 0.7
            elif slope[i] < threshold[7]:
                label[i] = 0.8
            else:
                label[i] = 0.9
    return label

def apply_pca(imfs_subset, n_components=1):
    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(imfs_subset.T).T
    return transformed[0]

def create_time_vector(num_samples, fs: float = 1.0, t0: float = 0.0):
    if fs <= 0:
        raise ValueError("Sampling frequency (fs) must be positive.")
    if num_samples <= 0:
        raise ValueError("Number of samples (num_samples) must be positive.")

    dt = 1.0 / fs
    t_end = t0 + (num_samples - 1) * dt
    t = np.linspace(t0, t_end, num_samples)
    return t

def calculate_imfs_metrics(imfs) -> pd.DataFrame:
    num_imfs = imfs.shape[0]
    num_samples = imfs.shape[1]
    
    t = create_time_vector(num_samples)

    # --- Input Validation ---
    if not isinstance(imfs, np.ndarray) or imfs.ndim != 2:
        print("Error: 'imfs' must be a 2D NumPy array.")
        return pd.DataFrame()
    if not isinstance(t, np.ndarray) or t.ndim != 1:
        print("Error: 't' must be a 1D NumPy array.")
        return pd.DataFrame()
    if imfs.shape[1] != len(t):
        print(f"Error: Number of columns of 'imfs' ({imfs.shape[1]}) must match the length of 't' ({len(t)}).")
        return pd.DataFrame()
    if len(t) < 2:
        print("Error: Time vector 't' must have at least 2 points.")
        return pd.DataFrame()

    dt = t[1] - t[0]
    fs = 1.0 / dt

    metrics_list = []

    for i in range(num_imfs):
        imf = imfs[i, :]
        component_label = i

        try:
            analytic_signal = hilbert(imf)

            amplitude_envelope = np.abs(analytic_signal)
            instantaneous_phase = np.unwrap(np.angle(analytic_signal))

            instantaneous_freq_rad = np.gradient(instantaneous_phase, dt)
            instantaneous_freq_hz = instantaneous_freq_rad / (2 * np.pi)

            valid_freq_mask = (instantaneous_freq_hz >= 0) & (instantaneous_freq_hz <= fs / 2)
            valid_freqs = instantaneous_freq_hz[valid_freq_mask]
            valid_amps = amplitude_envelope[valid_freq_mask]

            weights = valid_amps**2
            sum_weights = np.sum(weights)
            if sum_weights > 1e-12:
                avg_freq_weighted = np.sum(weights * valid_freqs) / sum_weights
            else:
                if len(valid_freqs) > 0:
                    avg_freq_weighted = np.mean(valid_freqs)
                else:
                    avg_freq_weighted = np.nan

            total_phase_change = instantaneous_phase[-1] - instantaneous_phase[0]
            num_cycles = total_phase_change / (2 * np.pi)
            if num_cycles < 0: num_cycles = 0

            avg_amplitude = np.mean(amplitude_envelope)
            if np.isnan(avg_amplitude): avg_amplitude = 0.0

            metrics_list.append({
                'IMF': component_label,
                'Average Frequency (Hz)': avg_freq_weighted,
                'Number of Cycles': num_cycles,
                'Average Amplitude': avg_amplitude
            })
        except Exception as e:
            print(f"Error processing {component_label}: {e}. Assigning NaN.")
            metrics_list.append({
                'IMF': component_label,
                'Average Frequency (Hz)': np.nan,
                'Number of Cycles': np.nan,
                'Average Amplitude': np.nan
            })

    if not metrics_list:
        metrics_df = pd.DataFrame()
        return pd.DataFrame()

    metrics_df = pd.DataFrame(metrics_list)
    metrics_df = metrics_df.set_index('IMF')

    return metrics_df

def label_imf(imfs_metrics, features_name = ['Average Frequency (Hz)', 'Number of Cycles'], n_clusters = 3, random_state = 42, n_init = 10):
    if n_clusters != 3:
        print(f"Warning: Current labeling logic (long/mid/short term) is designed for n_clusters=3. You provided {n_clusters}.")

    df = imfs_metrics.copy()
    if 'Original Index' not in df.columns:
         df['Original Index'] = df.index

    # --- Phần tiền xử lý và phân cụm ---
    features = df[features_name]
    if features.isnull().values.any():
        print("Warning: Features contain NaN values. Filling with mean.")
        features = features.fillna(features.mean())

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    cluster_labels = kmeans.fit_predict(scaled_features)
    df['Cluster'] = cluster_labels

    # --- Gán nhãn cụm dựa trên tần số trung bình ---
    try:
        cluster_avg_metric = df.groupby('Cluster')[features_name[0]].mean()
        sorted_clusters = cluster_avg_metric.sort_values()
        long_term_cluster_label = sorted_clusters.index[0]
        mid_term_cluster_label = sorted_clusters.index[1]
        short_term_cluster_label = sorted_clusters.index[2]

        label_map = {
            long_term_cluster_label: "long_term",
            mid_term_cluster_label: "mid_term",
            short_term_cluster_label: "short_term"
        }
        numeric_label_map = {v: k for k, v in label_map.items()}

    except IndexError:
         print(f"Error: Could not determine long/mid/short term labels. Check if n_clusters is {n_clusters} and data is sufficient.")
         return None
    except Exception as e:
        print(f"An error occurred during cluster sorting: {e}")
        return None

    # --- Tìm index gần tâm cụm nhất ---
    centroids_scaled = kmeans.cluster_centers_
    closest_indices_map = {}

    for cluster_num in range(n_clusters):
        indices_in_cluster = df[df['Cluster'] == cluster_num].index
        if len(indices_in_cluster) == 0:
            continue # Bỏ qua nếu cụm rỗng
        scaled_features_in_cluster = scaled_features[cluster_labels == cluster_num]
        original_indices_in_cluster = df.loc[cluster_labels == cluster_num, 'Original Index'].values

        if len(scaled_features_in_cluster) == 0: # Kiểm tra lại phòng trường hợp lỗi logic
             continue
        centroid_k = centroids_scaled[cluster_num].reshape(1, -1) # Reshape để tính khoảng cách
        distances = pairwise_distances(scaled_features_in_cluster, centroid_k, metric='euclidean').flatten()
        min_dist_local_idx = np.argmin(distances)
        closest_original_index = original_indices_in_cluster[min_dist_local_idx]
        closest_indices_map[cluster_num] = closest_original_index

    # --- Chuẩn bị kết quả cuối cùng ---
    components_by_cluster = df.groupby('Cluster')['Original Index'].apply(list).to_dict()

    result_dict = {}
    for term_label, numeric_label in numeric_label_map.items():
        result_dict[term_label] = {
            "all_indices": components_by_cluster.get(numeric_label, []),
            "closest_index": closest_indices_map.get(numeric_label, None)
        }

    return result_dict

def write_model_obj_after_train(series, 
                                model_driver_function, 
                                dump_file, 
                                x_train=None, 
                                y_train=None,
                                reshape=False
                               ):
    if((series is None) and (x_train is None or y_train is None)):
        raise TypeError("If you don't submit a series, you must suppy x_train and y_train manually!")
    if(series is not None):
        train = return_data_with_lagged_arrays(series)
    if(x_train is None):
        x_train = train[:, 1:(train.shape[1])]
        if reshape:
            x_train = x_train.reshape((x_train.shape[0],  x_train.shape[1], 1))
    if(y_train is None):
        y_train = train[0:train.shape[0], 0]
    os.makedirs(dump_file, exist_ok=True)
    model_driver_function(x_train, y_train, dump_file)

def read_model_obj_and_pred(series, 
                            dumped_model_obj, 
                            x_test=None, 
                            loading_function=load_model, 
                            reshape=False):
    custom_objects_dict = {'Huber': Huber, 'k_sum': k_sum, 'tf_reducesum': tf_reducesum, 'tf_softmax': tf_softmax, 'k_softmax': k_softmax, 'slice_last_timestep': slice_last_timestep, 'slice_output': slice_output, 'reshape_output': reshape_output} 
    if loading_function == load_model:
        model=load_model(dumped_model_obj, custom_objects=custom_objects_dict)
    else:
        model=loading_function(dumped_model_obj)
    if(series is not None):
        test=return_data_with_lagged_arrays(series)
        x_test=test[:, 1:(test.shape[1])]
        if reshape:
            x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))
    return model.predict(x_test)

import shap.maskers

def read_model_obj_pred_explain(series, 
                            dumped_model_obj, 
                            x_test=None, 
                            loading_function=load_model, 
                            reshape=False,
                            file_shap_csv=None,
                            df_train=None):
    custom_objects_dict = {'Huber': Huber, 'k_sum': k_sum, 'tf_reducesum': tf_reducesum, 'tf_softmax': tf_softmax, 'k_softmax': k_softmax, 'slice_last_timestep': slice_last_timestep, 'slice_output': slice_output, 'reshape_output': reshape_output} 
    if loading_function == load_model:
        model=load_model(dumped_model_obj, custom_objects=custom_objects_dict)
    else:
        model=loading_function(dumped_model_obj)
    if(series is not None):
        test=return_data_with_lagged_arrays(series)
        x_test=test[:, 1:(test.shape[1])]
        if reshape:
            x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    if (file_shap_csv is not None) and (df_train is not None):
        train = return_data_with_lagged_arrays(df_train)
        x_train = train[:, 1:(train.shape[1])]
        if reshape:
            x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
        x_train_flat = x_train.reshape((x_train.shape[0], -1))
        model_predict = lambda x: model.predict(x.reshape((x.shape[0], x.shape[1], 1)))
        mask = shap.maskers.Independent(x_train_flat[:50])
        explainer = shap.Explainer(model_predict, masker=mask, feature_names=[f'lag_{i+1}' for i in range(x_train.shape[1])])
        shap_values = explainer(x_test.reshape((x_test.shape[0], -1)))
        shap_df = pd.DataFrame(shap_values.values, columns=shap_values.feature_names)
        shap_df.to_csv(file_shap_csv, index=False)

    return model.predict(x_test)

def tf_softmax(x):
    return tf.nn.softmax(x, axis=1)

def tf_reducesum(x):
    return tf.reduce_sum(x, axis=1)

def k_sum(t):
    return K.sum(t, axis=1)

def k_softmax(t):
    return K.softmax(t, axis=1)

def slice_last_timestep(tensor):
    return tensor[:, -1, :]

def slice_output(s):
    return s

def reshape_output(s):
    return (s[0], s[2])

def lstm_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_units=NUM_UNITS):

    input_shape = (x_train.shape[1], x_train.shape[2])

    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(LSTM(units=num_units, return_sequences=True, activation='relu'))
    model.add(LSTM(units=num_units, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(num_units, activation='tanh'))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='tanh'))

    loss_fn = Huber(delta=DELTA)  # Thay đổi hàm mất mát thành Huber loss
    model.compile(optimizer='adam', loss = loss_fn)

    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model.save(os.path.join(dump_file, f"model.keras"))

def bilstm_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_units=NUM_UNITS):
    input_shape = (x_train.shape[1], x_train.shape[2])

    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Bidirectional(LSTM(units=num_units, return_sequences=True, activation='relu')))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(units=num_units, return_sequences=False)))
    model.add(Dense(num_units, activation='tanh'))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='tanh'))
    
    loss_fn = Huber(delta=DELTA)  # Thay đổi hàm mất mát thành Huber loss
    model.compile(optimizer='adam', loss=loss_fn)
    # model.compile(optimizer='adam', loss='mae')
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model.save(os.path.join(dump_file, f"model.keras"))

def gru_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_units=NUM_UNITS):
    input_shape = (x_train.shape[1], x_train.shape[2])

    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(GRU(units=num_units, return_sequences=True, activation='relu'))
    model.add(GRU(units=num_units, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(units=num_units, activation='tanh'))
    model.add(Dense(units=1, activation='tanh'))
    loss_fn = Huber(delta=DELTA)  # Thay đổi hàm mất mát thành Huber loss
    model.compile(optimizer='adam', loss=loss_fn)

    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model.save(os.path.join(dump_file, f"model.keras"))

def lstm_attention_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_units=NUM_UNITS):
    if len(x_train.shape) != 3:
        raise ValueError(f"Expected x_train to have 3 dimensions (samples, time_steps, features), but got shape {x_train.shape}")
    
    input_shape = (x_train.shape[1], x_train.shape[2])
    inputs = Input(shape=input_shape)
    lstm_out = LSTM(num_units, return_sequences=True, name='lstm_layer')(inputs)
    attention_scores = Dense(1, activation='tanh', name='attention_score_vec')(lstm_out) # Shape: (batch, time_steps, 1)
    attention_weights = Lambda(
        tf_softmax,
        output_shape=slice_output,
        name='attention_weights'
    )(attention_scores) # Shape: (batch, time_steps, 1)
    weighted_lstm_out = Multiply(name='weighted_lstm_outputs')([lstm_out, attention_weights])
    context_vector = Lambda(
        tf_reducesum,
        output_shape=reshape_output,
        name='context_vector'
    )(weighted_lstm_out) # Shape: (batch, num_units)
    outputs = Dense(1, activation='linear', name='output_layer')(context_vector) # Use 'linear' for regression

    # --- Build and Compile Model ---
    loss_fn = Huber(delta=DELTA)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss=loss_fn)

    # --- Train Model ---
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, f"model.keras"))

def lstm_bahdanau_attention_driver(x_train, y_train, dump_file):
    inputs = Input(shape=(x_train.shape[1], x_train.shape[2]))
    lstm_out = LSTM(64, return_sequences=True)(inputs)

    # Bahdanau Attention
    score = Dense(1)(lstm_out)
    attention_weights = Activation(k_softmax)(score)
    context_vector = Multiply()([lstm_out, attention_weights])
    context_vector = Lambda(k_sum)(context_vector)

    outputs = Dense(1, activation='linear')(context_vector)

    model = Model(inputs, outputs)
    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)
    model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
    model.save(os.path.join(dump_file, 'model.keras'))

def residual_block(x, dilation_rate, nb_filters, kernel_size, dropout_rate, activation='relu', use_spatial_dropout=True):
    prev_x = x

    conv1 = Conv1D(filters=nb_filters,
                   kernel_size=kernel_size,
                   dilation_rate=dilation_rate,
                   padding='causal', 
                   name=f'res_block_d{dilation_rate}_conv1')(x)
    act1 = Activation(activation, name=f'res_block_d{dilation_rate}_act1')(conv1)
    if use_spatial_dropout:
        drop1 = SpatialDropout1D(dropout_rate, name=f'res_block_d{dilation_rate}_sdrop1')(act1)
    else:
        drop1 = Dropout(dropout_rate, name=f'res_block_d{dilation_rate}_drop1')(act1)

    conv2 = Conv1D(filters=nb_filters,
                   kernel_size=kernel_size,
                   dilation_rate=dilation_rate,
                   padding='causal', 
                   name=f'res_block_d{dilation_rate}_conv2')(drop1)
    act2 = Activation(activation, name=f'res_block_d{dilation_rate}_act2')(conv2)
    if use_spatial_dropout:
        drop2 = SpatialDropout1D(dropout_rate, name=f'res_block_d{dilation_rate}_sdrop2')(act2)
    else:
        drop2 = Dropout(dropout_rate, name=f'res_block_d{dilation_rate}_drop2')(act2)

    
    input_channels = K.int_shape(prev_x)[-1]
    if input_channels != nb_filters:
        shortcut = Conv1D(filters=nb_filters,
                          kernel_size=1,
                          padding='same', # 'same' hay 'causal' cho kernel 1x1 đều như nhau
                          name=f'res_block_d{dilation_rate}_shortcut')(prev_x)
    else:
        shortcut = prev_x

    res_x = Add(name=f'res_block_d{dilation_rate}_add')([shortcut, drop2])

    return res_x


def tcn_driver(x_train, y_train, dump_file,
               batch_size=BATCH_SIZE, epochs=EPOCHS, num_filters=NUM_FILTERS,
               kernel_size=KERNEL_SIZE, dilations=DILATIONS, dropout_rate=DROPOUT_RATE, 
               tcn_activation=TCN_ACTIVATION,
               use_spatial_dropout=USE_SPATIAL_DROPOUT):

    input_shape = (x_train.shape[1], x_train.shape[2]) # (time_steps, features)

    inputs = Input(shape=input_shape)
    x = inputs
    for i, d in enumerate(dilations):
        x = residual_block(x,
                           dilation_rate=d,
                           nb_filters=num_filters,
                           kernel_size=kernel_size,
                           dropout_rate=dropout_rate,
                           activation=tcn_activation,
                           use_spatial_dropout=use_spatial_dropout)
    output_slice = Lambda(
        slice_last_timestep,
        output_shape=reshape_output,
        name='slice_last_timestep'
    )(x)
    dense1 = Dense(num_filters // 2, activation='tanh', name='dense_1')(output_slice)
    drop_dense1 = Dropout(dropout_rate, name='dropout_dense_1')(dense1)
    outputs = Dense(1, activation='linear', name='output_dense')(drop_dense1)

    model = Model(inputs=inputs, outputs=outputs)

    # --- Compile Model ---
    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)

    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, f"model.keras"))

def tcn_attention_driver(x_train, y_train, dump_file,
                         batch_size=BATCH_SIZE,
                         epochs=EPOCHS,
                         num_filters=NUM_FILTERS,
                         kernel_size=KERNEL_SIZE,
                         dilations=DILATIONS,
                         dropout_rate=DROPOUT_RATE,
                         tcn_activation=TCN_ACTIVATION,
                         use_spatial_dropout=USE_SPATIAL_DROPOUT,
                         attention_units=ATTENTION_UNITS):

    input_shape = (x_train.shape[1], x_train.shape[2]) # (timesteps, features)
    timesteps = input_shape[0] # Lấy số bước thời gian

    # Sử dụng Functional API
    inputs = Input(shape=input_shape)
    x = inputs

    # --- Xếp chồng các khối TCN ---
    for i, d in enumerate(dilations):
        x = residual_block(x,
                           dilation_rate=d,
                           nb_filters=num_filters,
                           kernel_size=kernel_size,
                           dropout_rate=dropout_rate,
                           activation=tcn_activation,
                           use_spatial_dropout=use_spatial_dropout)
    tcn_output = x

    # --- Cơ chế Attention ---
    attention_energy = Dense(attention_units, activation='tanh', name='attention_energy')(tcn_output)
    attention_scores = Dense(1, activation='linear', name='attention_score_vec')(attention_energy)
    attention_weights = Activation(k_softmax, name='attention_weights')(attention_scores)
    
    # Hoặc sử dụng Permute nếu cần thiết (tùy phiên bản Keras/TF):
    # attention_scores_permuted = Permute((2, 1))(attention_scores) # (batch, 1, timesteps)
    # attention_weights_permuted = Activation('softmax', name='attention_weights')(attention_scores_permuted) # (batch, 1, timesteps)
    # attention_weights = Permute((2, 1))(attention_weights_permuted) # (batch, timesteps, 1)

    weighted_sequence = Multiply(name='attention_weighted_sequence')([tcn_output, attention_weights])

    context_vector = Lambda(
        k_sum,
        output_shape=reshape_output,
        name='attention_context_vector'
    )(weighted_sequence)

    # --- Các lớp Dense cuối cùng ---
    dense1 = Dense(num_filters // 2, activation='tanh', name='dense_1')(context_vector)
    drop_dense1 = Dropout(dropout_rate, name='dropout_dense_1')(dense1)
    outputs = Dense(1, activation='linear', name='output_dense')(drop_dense1)

    # --- Tạo và Biên dịch Mô hình ---
    model = Model(inputs=inputs, outputs=outputs)

    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)

    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, f"model.keras"))

def hybrid_lstm_tcn_driver(x_train, y_train, dump_file,
                           batch_size=BATCH_SIZE,
                           epochs=EPOCHS,
                           lstm_units=LSTM_UNITS,
                           tcn_filters=NUM_FILTERS, # Đổi tên từ num_filters
                           kernel_size=KERNEL_SIZE,
                           dilations=DILATIONS,
                           dropout_rate=DROPOUT_RATE,
                           tcn_activation=TCN_ACTIVATION,
                           use_spatial_dropout=USE_SPATIAL_DROPOUT):

    input_shape = (x_train.shape[1], x_train.shape[2]) # (timesteps, features)

    # Sử dụng Functional API
    inputs = Input(shape=input_shape)

    # --- Lớp LSTM ---
    lstm_out = LSTM(units=lstm_units,
                    return_sequences=True,
                    dropout=dropout_rate, # Dropout cho input/output gates
                    recurrent_dropout=dropout_rate, # Dropout cho recurrent state
                    name='lstm_layer')(inputs)

    # --- Xếp chồng các khối TCN ---
    x = lstm_out
    for i, d in enumerate(dilations):
        x = residual_block(x,
                           dilation_rate=d,
                           nb_filters=tcn_filters, # Sử dụng tcn_filters
                           kernel_size=kernel_size,
                           dropout_rate=dropout_rate, # Có thể dùng chung hoặc riêng dropout rate
                           activation=tcn_activation,
                           use_spatial_dropout=use_spatial_dropout)

    # --- Lấy Output cuối cùng ---
    output_slice = Lambda(
        slice_last_timestep,
        output_shape=reshape_output,
        name='slice_last_timestep'
    )(x)

    # --- Các lớp Dense cuối cùng ---
    dense1 = Dense(tcn_filters // 2, activation='tanh', name='dense_1')(output_slice)
    drop_dense1 = Dropout(dropout_rate, name='dropout_dense_1')(dense1)
    outputs = Dense(1, activation='linear', name='output_dense')(drop_dense1)

    # --- Tạo và Biên dịch Mô hình ---
    model = Model(inputs=inputs, outputs=outputs)

    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, f"model.keras"))

def linear_regression_driver(x_train, y_train, dump_file,
                             batch_size=BATCH_SIZE,
                             epochs=EPOCHS):
    input_shape = (x_train.shape[1], x_train.shape[2]) # (timesteps, features)
    inputs = Input(shape=input_shape)
    x = Flatten(name='flatten_input')(inputs)
    outputs = Dense(1, activation='linear', name='linear_regression_output')(x)
    model = Model(inputs=inputs, outputs=outputs)
    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)
    y_train = y_train.reshape(-1, 1)
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, f"model.keras"))

def transformer_encoder_driver(x_train, y_train, dump_file, num_heads=NUM_HEADS, key_dim=KEY_DIM):
    inputs = Input(shape=(x_train.shape[1], x_train.shape[2]))

    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(inputs, inputs)
    attention_output = Dropout(0.1)(attention_output)
    attention_output = LayerNormalization(epsilon=EPSILON)(inputs + attention_output)

    # Feed Forward
    ffn = Dense(64, activation='relu')(attention_output)
    ffn_output = Dense(x_train.shape[2])(ffn)
    ffn_output = Dropout(0.1)(ffn_output)
    outputs = LayerNormalization(epsilon=EPSILON)(attention_output + ffn_output)

    # Lấy bước cuối cùng (cho chuỗi dài)
    final_output = Lambda(slice_last_timestep)(outputs)
    out = Dense(1, activation='linear')(final_output)

    model = Model(inputs=inputs, outputs=out)
    loss_fn = Huber(delta=DELTA)
    model.compile(optimizer='adam', loss=loss_fn)
    model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
    model.save(os.path.join(dump_file, 'model.keras'))

def ann_regression_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_nodes_at_each_layer=NUM_NODES):
    n= num_nodes_at_each_layer
    # Build ANN
    ann = Sequential()
    #The model expects rows of data with  input_dim variables
    #The first hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, input_dim = (x_train.shape[1]), activation='relu'))
    #The second hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    # Adding the output layer
    ann.add(Dense(units=1, activation='tanh'))
    # Compiling the ANN
    ann.compile(optimizer = 'adam', loss = 'mean_squared_error')
    # Training the ANN on the training set
    ann.fit(x_train, y_train, batch_size, epochs, verbose=1)
    # Dump Keras ANN model object
    ann.save(os.path.join(dump_file, f"model.keras"))

def final_ann_regression_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_nodes_at_each_layer=NUM_NODES):
    n= num_nodes_at_each_layer
    # Build ANN
    ann = Sequential()
    #The model expects rows of data with  input_dim variables
    #The first hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, input_dim = (x_train.shape[1]), activation='relu'))
    #The second hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    # Adding the output layer
    ann.add(Dense(units=1, activation='tanh'))
    # Compiling the ANN
    ann.compile(optimizer = 'adam', loss = 'mean_squared_error')
    # Training the ANN on the training set
    ann.fit(x_train, y_train, batch_size, epochs, verbose=1)
    # Dump Keras ANN model object
    ann.save(os.path.join(dump_file, f"model.keras"))

def custom_deep_ann_regression_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_nodes_at_each_layer=NUM_NODES):
    n= num_nodes_at_each_layer
    # Build ANN
    ann = Sequential()
    #The model expects rows of data with  input_dim variables
    #The first hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, input_dim = (x_train.shape[1]), activation='relu'))
    #The second hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    #The third hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    #The fourth hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    #The fifth hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    # Adding the output layer
    ann.add(Dense(units=1, activation='tanh'))
    # Compiling the ANN
    ann.compile(optimizer = 'adam', loss = 'mean_squared_error')
    # Training the ANN on the training set
    ann.fit(x_train, y_train, batch_size, epochs, verbose=1)
    # Dump Keras ANN model object
    ann.save(os.path.join(dump_file, f"model.keras"))


def ann_classifier_driver(x_train, y_train, dump_file, batch_size=BATCH_SIZE, epochs=EPOCHS, num_nodes_at_each_layer=NUM_NODES):
    n= num_nodes_at_each_layer
    # Build ANN
    ann = Sequential()
    #The model expects rows of data with  input_dim variables
    #The first hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, input_dim = (x_train.shape[1]), activation='relu'))
    #The second hidden layer has n nodes and uses the relu activation function.
    ann.add(Dense(n, activation='relu'))
    # Adding the output layer
    ann.add(Dense(units=1, activation='sigmoid'))
    # Compiling the ANN
    ann.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
    # Training the ANN on the training set
    ann.fit(x_train, y_train, batch_size, epochs, verbose=1)
    # Dump Keras ANN model object
    ann.save(os.path.join(dump_file, f"model.keras"))

def cnn_attention_classifier_driver(x_train, y_train, dump_file,
                                    batch_size=BATCH_SIZE,
                                    epochs=EPOCHS,
                                    num_filters=64,
                                    kernel_size=3,
                                    attention_units=32,
                                    dropout_rate=0.3):
    input_shape = (x_train.shape[1], x_train.shape[2])  # (timesteps, features)
    inputs = Input(shape=input_shape)

    # --- CNN Layer ---
    x = Conv1D(filters=num_filters, kernel_size=kernel_size, padding='same', activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(dropout_rate)(x)

    # --- Attention Layer ---
    attention_scores = Dense(attention_units, activation='tanh')(x)
    attention_weights = Dense(1, activation='softmax')(attention_scores)
    weighted_output = Multiply()([x, attention_weights])
    context_vector = Lambda(k_sum)(weighted_output)

    # --- Dense Classifier ---
    x = Dense(64, activation='relu')(context_vector)
    x = Dropout(dropout_rate)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, output)

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model.save(os.path.join(dump_file, "model.keras"))

def bilstm_attention_classifier_driver(x_train, y_train, dump_file,
                                       batch_size=BATCH_SIZE, epochs=EPOCHS,
                                       num_units=64, dropout_rate=0.3):
    input_shape = (x_train.shape[1], x_train.shape[2])
    inputs = Input(shape=input_shape)
    
    x = Bidirectional(LSTM(units=num_units, return_sequences=True))(inputs)
    attention = Dense(1, activation='tanh')(x)
    attention_weights = Activation('softmax')(attention)
    context = Multiply()([x, attention_weights])
    context_vector = Lambda(k_sum)(context)
    
    x = Dense(64, activation='relu')(context_vector)
    x = Dropout(dropout_rate)(x)
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs, output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)
    model.save(os.path.join(dump_file, "model.keras"))

def transformer_classifier_driver(x_train, y_train, dump_file,
                                  num_heads=4, key_dim=64,
                                  dropout_rate=0.2):
    inputs = Input(shape=(x_train.shape[1], x_train.shape[2]))
    x = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(inputs, inputs)
    x = Dropout(dropout_rate)(x)
    x = LayerNormalization(epsilon=1e-6)(x + inputs)

    ffn = Dense(128, activation='relu')(x)
    ffn = Dense(x_train.shape[2])(ffn)
    x = Dropout(dropout_rate)(ffn)
    x = LayerNormalization(epsilon=1e-6)(x + inputs)

    final_vector = Lambda(slice_last_timestep)(x)
    out = Dense(1, activation='sigmoid')(final_vector)

    model = Model(inputs, out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=1)
    model.save(os.path.join(dump_file, "model.keras"))

def resnet1d_classifier_driver(x_train, y_train, dump_file, 
                               filters=64, kernel_size=3, blocks=3,
                               dropout_rate=0.3):
    inputs = Input(shape=(x_train.shape[1], x_train.shape[2]))
    x = inputs

    for i in range(blocks):
        shortcut = x
        x = Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Conv1D(filters, kernel_size, padding='same')(x)
        x = BatchNormalization()(x)
        x = Add()([shortcut, x])
        x = Activation('relu')(x)
        x = Dropout(dropout_rate)(x)

    x = GlobalAveragePooling1D()(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=1)
    model.save(os.path.join(dump_file, "model.keras"))

def gru_attention_classifier_driver(x_train, y_train, dump_file):
    inputs = Input(shape=(x_train.shape[1], x_train.shape[2]))
    x = GRU(64, return_sequences=True)(inputs)
    attention_scores = Dense(1, activation='tanh')(x)
    attention_weights = Activation('softmax')(attention_scores)
    context_vector = Multiply()([x, attention_weights])
    context_vector = Lambda(k_sum)(context_vector)

    x = Dense(64, activation='relu')(context_vector)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=1)
    model.save(os.path.join(dump_file, "model.keras"))

def deep_mlp_classifier_driver(x_train, y_train, dump_file,
                               num_layers=4, num_units=128,
                               dropout_rate=0.4):
    inputs = Input(shape=(x_train.shape[1],))
    x = inputs
    for _ in range(num_layers):
        x = Dense(num_units, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(dropout_rate)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=1)
    model.save(os.path.join(dump_file, "model.keras"))

def xgboost_classifier_driver(x_train, y_train, dump_file):
    model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss')
    model.fit(x_train, y_train)
    joblib.dump(model, os.path.join(dump_file, "model"))

def rf_classifier_driver(x_train, y_train, dump_file):
    classifier = RandomForestClassifier(n_estimators=NUM_ESTIMATORS, max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
    classifier.fit(x_train, y_train)
    # Dump Sklearn RF model object
    joblib.dump(classifier, os.path.join(dump_file, "model"))

def lightgbm_classifier_driver(x_train, y_train, dump_file):
    model = LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05)
    model.fit(x_train, y_train)
    joblib.dump(model, os.path.join(dump_file, "model"))

def catboost_classifier_driver(x_train, y_train, dump_file):
    model = CatBoostClassifier(iterations=200, learning_rate=0.05, depth=5, verbose=0)
    model.fit(x_train, y_train)
    joblib.dump(model, os.path.join(dump_file, "model"))

def read_model_obj_and_return_exp_pred_proba_use_shap(x_train, x_test, dumped_model_obj, loading_function=joblib.load, feature_names=None, y_test=None, file_shap_csv=None):
    # loading_function = load_model
    model_obj=loading_function(dumped_model_obj) # loading_function is joblib.load for default

    if feature_names is None:
        feature_names = [str(i) for i in range(x_train.shape[1])]

    explainer =   shap.TreeExplainer(model_obj, feature_names=feature_names)
    shap_values = explainer(x_test)

    random_list = np.random.randint(0, x_test.shape[0], 10)
    
    shap.initjs()
    # for i in random_list:
    #     shap.plots.waterfall(shap_values[i, : , 1])
    # mean values
    # shap.plots.bar(shap_values[:, : , 1], max_display=None)
    # shap.plots.bar(shap_values, max_display=None)
    if file_shap_csv is not None:
        shap_df = pd.DataFrame(shap_values.values, columns=shap_values.feature_names)
        shap_df.to_csv(file_shap_csv, index=False)
    return model_obj.predict_proba(x_test)


def read_model_obj_and_return_exp_pred_proba(x_train, x_test, dumped_model_obj, loading_function=joblib.load, feature_names=None, y_test=None, save_dir=None):
    if save_dir != None:
        os.makedirs(save_dir, exist_ok=True)
    model_obj=loading_function(dumped_model_obj) # loading_function is joblib.load for default

    if feature_names is None:
        feature_names = [str(i) for i in range(x_train.shape[1])]
    explainer = lime_tabular.LimeTabularExplainer(x_train, mode="classification", feature_names=feature_names, class_names=["Down","Up"])  
    explanation_predict_proba = []
    explanation_dicts = []
    for i in range(x_test.shape[0]):
        explanation = explainer.explain_instance(x_test[i],model_obj.predict_proba, num_features=x_train.shape[1])
        explanation_predict_proba.append(explanation.predict_proba)
        exp_dict = dict(explanation.as_list())
        explanation_dicts.append(exp_dict)

        fig = explanation.as_pyplot_figure()
        fig.savefig(f"{save_dir}lime_explanation_{i}.png", bbox_inches='tight')
        plt.close(fig)
    return np.array(explanation_predict_proba), explanation_dicts

def determine_reliable_predictions(exp_pred_proba_arr, y_test, reliability_level=0.5):
    rel_pred=[]
    rl=reliability_level
    for i, j  in zip(exp_pred_proba_arr, y_test):
        if i[0] >= rl and j == 0:
            rel_pred.append(1)
        elif i[1] >= rl and j == 1:
            rel_pred.append(1)
        elif i[0] >= rl and j == 1:
            rel_pred.append(0)
        elif i[1] >= rl and j == 0:
            rel_pred.append(0)
        else:
            rel_pred.append(np.NaN)
    return rel_pred

# Hitrate calculation after LIME integration, returns norp and hitrate as a tuple
def compute_hitrate_after_lime(rel_pred_list):
    l=rel_pred_list
    nort= l.count(1) # Number of reliable true predictions
    norf= l.count(0) # Numner of reliable false predictions
    norp = nort + norf # number of reliable predictions

    if norp == 0:
        # print("There is no reliable prediction!")
        return 0,0
    hitrate = nort / norp
    # print("Hitrate on relable predictions after LIME ıntegration is: " + str(hitrate))
    return norp,hitrate

# Returns hitrate and norp for a spesific reliability level
def compute_reliability_vs_norp_tradeoff(ll, ul, step, exp_pred_proba_arr, y_test):
    # ll: relibility lower limit which cannot be smaller than 0.5 
    # ul: reliability upper limit which cannnot exceed 1.0
    # step: should be 0.01 minimum and 0.1 at maximum
    output_df=pd.DataFrame()
    norps=[]
    hitrates=[]
    
    try:
        np_range=np.arange(ll, ul, step)
        list_range=list(np_range)
        list_range.append(ul)

        for i in list_range:
        # obtain reliable predictions list
            rel_pred=determine_reliable_predictions(exp_pred_proba_arr, y_test, i)
            t=compute_hitrate_after_lime(rel_pred)
            norps.append(t[0])
            hitrates.append(t[1])

        output_df['Reliability Levels']=list_range
        output_df['Number of Rel Preds']=norps
        output_df['Hitrates']=hitrates
    except:
        if((np.isreal(ll) and np.isreal(ul) and np.isreal(step)) is not True):
            print("Lower limit, upper limit and step values must be real numbers!")
            raise ValueError
        elif( ll >= ul):
            print("Lower limit cannot be greater than upper limit!")
            raise ValueError
        elif(ll < 0.5):
            print("Lower limit cannot be smaller than 0.5!")
            raise ValueError
        elif(ul > 1.0):
            print("Upper limit cannot be greater than 1.0!")
            raise ValueError
        elif((0.1 >= step >= 0.01) is not True):
            print("Step must be in-between 0.01 and 0.1 range!")
            raise ValueError
        else:
            raise ValueError
    else:
        pass

    return output_df

def other_metrics(y_true, y_prob):
    y_pred = np.where(y_prob > 0.5, 1, 0)
    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    return acc, precision, recall, f1, roc_auc
    
def save_metrics_to_csv(metrics, model_name, data_name, metric_file=f"{OUTPUT_PATH}metric.csv"):
    """
    Lưu/thêm dữ liệu metrics vào file CSV.

    Args:
        metrics (dict): Dictionary chứa các chỉ số kết quả.
        model_name (str): Tên của model.
        data_name (str): Tên của data.
        model_metric_file (str): Tên file CSV ưu tiên model.
        data_metric_file (str): Tên file CSV ưu tiên data.
    """

    # --- Xử lý file metric.csv ---
    # Xác định header và data row cho file này
    model_first_headers = ['Model', 'Dataset'] + list(metrics.keys())
    model_first_row = [model_name, data_name] + list(metrics.values())

    # Kiểm tra file tồn tại để quyết định có ghi header hay không
    model_file_exists = os.path.isfile(metric_file)

    try:
        # Mở file ở chế độ append ('a'), tạo nếu chưa có
        # newline='' để tránh dòng trống thừa trong file CSV trên Windows
        with open(metric_file, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            # Nếu file mới được tạo (hoặc trống), ghi header
            if not model_file_exists or os.path.getsize(metric_file) == 0:
                writer.writerow(model_first_headers)
            # Ghi dòng dữ liệu
            writer.writerow(model_first_row)
        print(f"Đã cập nhật file: {metric_file}")
    except IOError as e:
        print(f"Lỗi khi ghi file {metric_file}: {e}")
    except Exception as e:
        print(f"Lỗi không xác định khi xử lý {metric_file}: {e}")
    

def evaluate_regression_models( DF, 
                                y_true_column_name, 
                                y_pred_column_name, 
                                model_name,
                                folder_data,
                                save_path=f'{OUTPUT_PATH}phase_1_evaluation.csv'):
    results = []

    # Tách ground truth & prediction
    y_true = DF[y_true_column_name].values
    y_pred = DF[y_pred_column_name].values
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    results.append({
        'Model name': model_name,
        'Data': folder_data,
        'Column': y_true_column_name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'R_squared': r2
    })

    # Ghi vào CSV
    df_result = pd.DataFrame(results)
    write_header = not os.path.exists(save_path)
    df_result.to_csv(save_path, index=False, mode='a', header=write_header)

def evaluate_classifier_on_df(DF, 
                               y_true_column_name, 
                               y_prob_column_name, 
                               model_name,
                               folder_data,
                               save_path=f'{OUTPUT_PATH}phase_2_evaluation.csv'):
    results = []

    # Loại bỏ các hàng thiếu dữ liệu
    valid_mask = ~(DF[y_true_column_name].isna() | DF[y_prob_column_name].isna())
    y_true = DF.loc[valid_mask, y_true_column_name].values
    y_prob = DF.loc[valid_mask, y_prob_column_name].values
    y_pred = (y_prob >= 0.5).astype(int)

    # Tính toán các metric
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)

    # Ghi kết quả
    results.append({
        'Model name': model_name,
        'Data': folder_data,
        'Column': y_true_column_name,
        "Accuracy": round(acc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "ROC AUC": round(roc_auc, 4),
        "TP": cm[1, 1],
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0]
    })

    # Ghi vào CSV
    df_result = pd.DataFrame(results)
    write_header = not os.path.exists(save_path)
    df_result.to_csv(save_path, index=False, mode='a', header=write_header)

def evaluate_ensemble_models(DF,
                             y_true_column_name, 
                             y_pred_column_name, 
                             model_name,
                             folder_data,
                             save_path=f'{OUTPUT_PATH}phase_2_evaluation.csv'):
    results = []

    y_true = DF[y_true_column_name].values
    y_pred = DF[y_pred_column_name].values

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    results.append({
        'Model name': model_name,
        'Data': folder_data,
        "Accuracy": round(acc, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "ROC AUC": round(roc_auc, 4),
        "TP": cm[1, 1],
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0]
    })

    # Ghi vào CSV
    df_result = pd.DataFrame(results)
    write_header = not os.path.exists(save_path)
    df_result.to_csv(save_path, index=False, mode='a', header=write_header)

def simulate_trading(prices, predictions, initial_balance=1000.0, trade_percent=0.1, sl_pct=0.015, tp_pct=0.02): 
    balance = initial_balance 
    trade_active = False 
    entry_price = None 
    direction = None 
    trades = [] 
    equity_curve = [balance]
    for i in range(len(prices)):
        price = prices[i]
        pred = predictions[i]

        if not trade_active:
            entry_price = price
            trade_size = balance * trade_percent
            if pred == 'up':
                direction = 'long'
            elif pred == 'down':
                direction = 'short'
            else:
                equity_curve.append(balance)
                continue
            trade_active = True
            trades.append({
                'Entry Index': i,
                'Entry': entry_price,
                'Direction': direction,
                'Trade Size': trade_size
            })
        else:
            tp = entry_price * (1 + tp_pct) if direction == 'long' else entry_price * (1 - tp_pct)
            sl = entry_price * (1 - sl_pct) if direction == 'long' else entry_price * (1 + sl_pct)
            exit_trade = None

            if direction == 'long':
                if price >= tp:
                    profit = trade_size * tp_pct
                    exit_trade = 'TP'
                elif price <= sl:
                    profit = -trade_size * sl_pct
                    exit_trade = 'SL'
            elif direction == 'short':
                if price <= tp:
                    profit = trade_size * tp_pct
                    exit_trade = 'TP'
                elif price >= sl:
                    profit = -trade_size * sl_pct
                    exit_trade = 'SL'

            if exit_trade:
                trades[-1].update({
                    'Exit Index': i,
                    'Exit': price,
                    'Result': exit_trade,
                    'Profit': profit,
                    'Balance Before': balance,
                    'Balance After': balance + profit
                })
                balance += profit
                trade_active = False

        equity_curve.append(balance)

    trades_df = pd.DataFrame(trades)

    # Metrics
    closed_trades = trades_df.dropna(subset=['Profit'])
    profits = closed_trades['Profit'].values
    wins = profits[profits > 0]
    losses = profits[profits < 0]

    metrics = {}
    metrics['Final Balance'] = balance
    metrics['Net Profit'] = profits.sum()
    metrics['Total Trades'] = len(closed_trades)
    metrics['Wins'] = len(wins)
    metrics['Losses'] = len(losses)
    metrics['Win Rate (%)'] = (len(wins) / len(closed_trades) * 100) if len(closed_trades) > 0 else 0
    metrics['Average Profit per Trade'] = profits.mean() if len(profits) > 0 else 0
    metrics['Profit Factor'] = wins.sum() / abs(losses.sum()) if len(losses) > 0 else np.inf
    metrics['Payoff Ratio'] = wins.mean() / abs(losses.mean()) if len(losses) > 0 else np.inf
    metrics['Win/Loss Ratio'] = len(wins) / len(losses) if len(losses) > 0 else np.inf
    metrics['ROI (%)'] = (balance - initial_balance) / initial_balance * 100

    equity_curve = np.array(equity_curve)
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / peak
    metrics['Max Drawdown (%)'] = drawdown.max() * 100

    returns = np.diff(equity_curve) / equity_curve[:-1]
    metrics['Sharpe Ratio'] = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

    max_win_streak = max_loss_streak = cur_win = cur_loss = 0
    for p in profits:
        if p > 0:
            cur_win += 1
            max_win_streak = max(max_win_streak, cur_win)
            cur_loss = 0
        elif p < 0:
            cur_loss += 1
            max_loss_streak = max(max_loss_streak, cur_loss)
            cur_win = 0
    metrics['Max Win Streak'] = max_win_streak
    metrics['Max Loss Streak'] = max_loss_streak

    avg_win = wins.mean() if len(wins) > 0 else 0 
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0 
    win_rate = len(wins) / len(closed_trades) if len(closed_trades) > 0 else 0 
    loss_rate = 1 - win_rate 
    metrics['Expectancy'] = win_rate * avg_win - loss_rate * avg_loss
    if 'Entry Index' in closed_trades and 'Exit Index' in closed_trades: 
        metrics['Average Holding Period'] = (closed_trades['Exit Index'] - closed_trades['Entry Index']).mean() 
    else: 
        metrics['Average Holding Period'] = np.nan

    return trades_df, metrics

def CompareRegressionModel(data_dir, 
                           model_driver, 
                           name,
                           reshape,
                           save_path=f'{OUTPUT_PATH}phase_1_evaluation.csv',
                          ):
    # Khởi tạo dữ liệu
    DF = pd.DataFrame()
    DF['price_org'] = read_x(data_dir)
    DF['price_scaled'] = read_and_scale_x(data_dir)
    DF['dir_obs_price'] = determine_direction(DF['price_org'], 1)

    # Tên thư mục
    folder_data = data_dir.split('/')[-1].split('.')[0].replace(' ', '_')
    model_output = f'{OUTPUT_PATH}{name}/models/{folder_data}/phase_1/'
    os.makedirs(model_output, exist_ok=True)

    # EMD decomposition
    emd = EMD()
    imfs = emd.emd(DF['price_scaled'].values)
    num_imfs = imfs.shape[0]
    for i in range(num_imfs):
        DF[f"imf_{i}"] = imfs[i]

    # Gán nhãn IMF theo kỳ hạn và tạo đặc trưng
    range_term = label_imf(calculate_imfs_metrics(imfs))
    for term, val in range_term.items():
        DF[term] = imfs[val['all_indices']].sum(axis=0)

    # Tách tập train/val/test
    d = split_train_validation_test(DF)
    DF_TRAIN = d['train']
    DF_VALIDATION = d['validation']
    DF_TEST = d['test']

    # Cấu hình phase 1
    input_columns = ['short_term', 'mid_term', 'long_term']
    output_columns = ['short_score', 'mid_score', 'long_score']

    # Huấn luyện và đánh giá từng mô hình
    for input_col, output_col in zip(input_columns, output_columns):
        folder = f"{model_output}{output_col}/"
        os.makedirs(folder, exist_ok=True)

        # Huấn luyện
        write_model_obj_after_train(series=DF_TRAIN[input_col].values,
                                    model_driver_function=model_driver,
                                    dump_file=folder,
                                    x_train=None,
                                    y_train=None, 
                                    reshape=reshape)

        # Dự đoán
        pred_val = read_model_obj_and_pred(series=DF_VALIDATION[input_col].values,
                                           dumped_model_obj=f'{folder}model.keras',
                                           reshape=reshape).reshape(-1)

        TEMP_DF = pd.DataFrame(index=DF_VALIDATION.index[LAG:])
        TEMP_DF[output_col] = np.reshape(pred_val, (len(pred_val),))
        TEMP_DF.dropna(subset=output_col, inplace=True)
        DF_VALIDATION_COPY = pd.concat([DF_VALIDATION[LAG+1:], TEMP_DF], axis=1)

        
        pred_test = read_model_obj_and_pred(series=DF_TEST[input_col].values,
                                            dumped_model_obj=f'{folder}model.keras',
                                            reshape=reshape).reshape(-1)
        TEMP_DF = pd.DataFrame(index=DF_TEST.index[LAG:])
        TEMP_DF[output_col] = np.reshape(pred_test, (len(pred_test),))
        TEMP_DF.dropna(subset=output_col, inplace=True)
        DF_TEST_COPY = pd.concat([DF_TEST[LAG+1:], TEMP_DF], axis=1)

        # Gán kết quả
        DF_COMBINED = pd.concat([DF_VALIDATION_COPY, DF_TEST_COPY], ignore_index=True)
        DF_COMBINED.dropna(subset=[input_col, output_col], inplace=True)

        # Đánh giá
        evaluate_regression_models(
            DF=DF_COMBINED,
            y_true_column_name=input_col,
            y_pred_column_name=output_col,
            model_name=name,
            folder_data=folder_data,
            save_path=save_path
        )

def CompareClassifierModel(data_dir, 
                           model_driver, 
                           name,
                           reshape,
                           save_path=f'{OUTPUT_PATH}imf_0_evaluation.csv',
                          ):
    # Khởi tạo dữ liệu
    DF = pd.DataFrame()
    DF['price_org'] = read_x(data_dir)
    DF['price_scaled'] = read_and_scale_x(data_dir)
    DF['dir_obs_price'] = determine_direction(DF['price_org'], 1)

    # Tên thư mục
    folder_data = data_dir.split('/')[-1].split('.')[0].replace(' ', '_')
    model_output = f'{OUTPUT_PATH}{name}/models/{folder_data}/phase_1/'
    os.makedirs(model_output, exist_ok=True)

    # EMD decomposition
    emd = EMD()
    imfs = emd.emd(DF['price_scaled'].values)
    num_imfs = imfs.shape[0]
    DF["imf_0"] = imfs[0]
    DF['dir_obs_imf_0']=determine_direction(DF['imf_0'])

    # Tách tập train/val/test
    d = split_train_validation_test(DF)
    DF_TRAIN = d['train']
    DF_VALIDATION = d['validation']
    DF_TEST = d['test']

    # Cấu hình phase 1
    x_train_column = 'imf_0'
    y_train_column = 'dir_obs_imf_0'
    output_column = 'pred_imf_0_class'

    # Huấn luyện và đánh giá từng mô hình
    folder = f"{model_output}{output_column}/"
    os.makedirs(folder, exist_ok=True)

    # Huấn luyện
    write_model_obj_after_train(series=DF_TRAIN[x_train_column].values,
                                model_driver_function=model_driver,
                                dump_file=folder,
                                x_train=None,
                                y_train=DF_TRAIN[y_train_column].values[LAG:], 
                                reshape=reshape)

    # Dự đoán
    pred_val = read_model_obj_and_pred(series=DF_VALIDATION[x_train_column].values,
                                       dumped_model_obj=f'{folder}model.keras',
                                       reshape=reshape).reshape(-1)

    TEMP_DF = pd.DataFrame(index=DF_VALIDATION.index[LAG:])
    TEMP_DF[output_column] = np.reshape(pred_val, (len(pred_val),))
    TEMP_DF.dropna(subset=output_column, inplace=True)
    DF_VALIDATION_COPY = pd.concat([DF_VALIDATION[LAG+1:], TEMP_DF], axis=1)

    
    pred_test = read_model_obj_and_pred(series=DF_TEST[x_train_column].values,
                                        dumped_model_obj=f'{folder}model.keras',
                                        reshape=reshape).reshape(-1)
    TEMP_DF = pd.DataFrame(index=DF_TEST.index[LAG:])
    TEMP_DF[output_column] = np.reshape(pred_test, (len(pred_test),))
    TEMP_DF.dropna(subset=output_column, inplace=True)
    DF_TEST_COPY = pd.concat([DF_TEST[LAG+1:], TEMP_DF], axis=1)

    # Gán kết quả
    DF_COMBINED = pd.concat([DF_VALIDATION_COPY, DF_TEST_COPY], ignore_index=True)
    DF_COMBINED.dropna(subset=[x_train_column, output_column], inplace=True)

    # Đánh giá
    evaluate_classifier_on_df(DF=DF_COMBINED, 
                               y_true_column_name=y_train_column, 
                               y_prob_column_name=output_column, 
                               model_name=name,
                               folder_data=folder_data,
                              save_path=save_path
                             )

def CompareEnsembleModel(data_dir,
                      ensemble_driver,
                      name):
    DF = pd.DataFrame()
    DF['price_org'] = read_x(data_dir)
    DF['price_scaled'] = read_and_scale_x(data_dir)
    DF['dir_obs_price'] = determine_direction(DF['price_org'], 1)

    folder_data = data_dir.split('/')[-1].split('.')[0]
    folder_data = folder_data.replace(' ', '_')
    model_output = OUTPUT_PATH + name + '/models/' + folder_data  + '/ensemble/'
    os.makedirs(model_output, exist_ok=True)

    emd = EMD()
    imfs = emd.emd(DF['price_scaled'].values)
    num_imfs = imfs.shape[0]

    for i in range(num_imfs):
        DF["imf_"+str(i)] = imfs[i]
    DF['dir_obs_imf_0']=determine_direction(DF['imf_0'])

    range_term = label_imf(calculate_imfs_metrics(imfs))
    for term, val in range_term.items():
        DF[term] = imfs[val['all_indices']].sum(axis=0)
        DF[f"diff_{term}"] = determine_difference(DF[term])
    
    d = split_train_validation_test(DF)
    DF_TRAIN = d['train']
    DF_VALIDATION = d['validation']
    DF_TEST = d['test']

    output_column = 'final_pred'
    x_train_columns = ['diff_short_term', 'diff_mid_term', 'diff_long_term', 'dir_obs_imf_0']
    y_train_column = 'dir_obs_price'

    write_model_obj_after_train(series=None,
                                model_driver_function=ensemble_driver,
                                dump_file=model_output,
                                x_train=DF_TRAIN[x_train_columns].values, 
                                y_train=DF_TRAIN[y_train_column].values)

    DF_COMBINED = pd.concat([DF_VALIDATION, DF_TEST], ignore_index=True)

    DF_COMBINED[output_column] = read_model_obj_and_pred(None, 
                                                         f'{model_output}model', 
                                                         DF_COMBINED[x_train_columns].values, 
                                                         loading_function=joblib.load)
    evaluate_ensemble_models(DF_COMBINED,
                             y_train_column, 
                             output_column, 
                             name,
                             folder_data)
    
