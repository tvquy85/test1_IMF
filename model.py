from utils import *

class OriginalModel:
    decomposition = None # default decomposition 
    model_driver = [ann_regression_driver, ann_classifier_driver]
    def __init__(self, DATA_DIR, decomposition=None, name=None, use_pretrained_models=False):
        if decomposition:
            self.decomposition = decomposition
        
        if name:
            self.name = name
        self.DF = pd.DataFrame() 
        self.use_pretrained_models = use_pretrained_models
            
        self.DATA_DIR = DATA_DIR
        self.DF = pd.DataFrame()
        self.DF['price_org'] = read_x(self.DATA_DIR)
        self.DF['price_scaled'] = read_and_scale_x(self.DATA_DIR)
        self.DF['dir_obs_price'] = determine_direction(self.DF['price_org'], 1)
        
        self.folder_data = self.DATA_DIR.split('/')[-1].split('.')[0]
        self.folder_data = self.folder_data.replace(' ', '_')
        
        self.phase_1_model_output = OUTPUT_PATH + self.name + '/models/' + self.folder_data  + '/phase_1/'
        self.phase_2_model_output = OUTPUT_PATH + self.name + '/models/' + self.folder_data  + '/phase_2/'

        # check if folder exist
        os.makedirs(self.phase_1_model_output, exist_ok=True)
        os.makedirs(self.phase_2_model_output, exist_ok=True)
        
        # create sub folders for models
        self.folder_result = OUTPUT_PATH + self.name + '/results/' + self.folder_data + '/'
        os.makedirs(self.folder_result, exist_ok=True)

    def set_mode(self, model_driver, ensemble_driver):
        # phase 1 setting
        if self.decomposition is None:
            # non-decomposing model 
            self.model_driver = model_driver
            
            self.input_columns_phase_1 = ['price_scaled'] * 2
            self.output_columns_phase_1 = ['pred_price', 'pred_class']
            
            self.model_folder_phase_1 = [f'{self.phase_1_model_output}regress/', f'{self.phase_1_model_output}class/']
            
            self.x_train_phase_1 = [None] * 2
            self.y_train_phase_1 = [None, self.DF_TRAIN['dir_obs_price'].values[LAG:]]
            
        else:
            # original model   
            self.model_driver = [model_driver[0]] * self.num_imfs + [model_driver[1]]
            
            self.input_columns_phase_1 = [f'imf_{i}' for i in range(self.num_imfs)] + ['imf_0']
            self.output_columns_phase_1 = ['pred_imf_'+str(i) for i in range(self.num_imfs)] + ['pred_imf_0_class']
            
            self.model_folder_phase_1 = [f'{self.phase_1_model_output}imf_{i}/' for i in range(self.num_imfs)] + [f'{self.phase_1_model_output}imf_0_class/']
            
            self.x_train_phase_1 = [None] * (self.num_imfs + 1)
            self.y_train_phase_1 = [None] * self.num_imfs + [self.DF_TRAIN['dir_obs_imf_0'].values[LAG:]]
            
        
        # phase 2 setting
        if self.decomposition is None:
            self.x_train_columns_phase_2 = ['pred_class', 'diff_pred_sum']
        else:
            self.x_train_columns_phase_2 = ['pred_imf_0_class', 'diff_pred_sum']
        self.ensemble_driver = ensemble_driver
        
        self.output_column_phase_2 = 'final_pred'
        self.y_train_column_phase_2 = 'dir_obs_price'
        
        self.model_folder_phase_2 = self.phase_2_model_output

    def decompose(self):
        if self.decomposition is None:
            return
        imfs = self.decomposition(self.DF['price_scaled'].values)
        self.num_imfs = imfs.shape[0]

        for i in range(self.num_imfs):
            self.DF["imf_"+str(i)] = imfs[i]

        self.DF['dir_obs_imf_0']=determine_direction(self.DF['imf_0'])
        
    def prepare_data(self):
        d = split_train_validation_test(self.DF)
        self.DF_TRAIN = d['train']
        self.DF_VALIDATION = d['validation']
        self.DF_TEST = d['test']

    def model_phase_1_predict(self, DF=None):
        TEMP_DF = pd.DataFrame(index=DF.index[LAG:])

        # return DF from model phase 1
        for (input_column, output_column, folder) in zip(self.input_columns_phase_1, self.output_columns_phase_1, self.model_folder_phase_1):
            pred = read_model_obj_and_pred(DF[input_column].values, f'{folder}model.keras')
            pred = pred.reshape(-1)
            TEMP_DF[output_column] = np.reshape(pred, (len(pred),))
            
        TEMP_DF['pred_sum'] = TEMP_DF[self.output_columns_phase_1].sum(axis=1)
        TEMP_DF['dir_pred_sum']=determine_direction(TEMP_DF['pred_sum'].values)
        TEMP_DF['diff_pred_sum']=determine_difference(TEMP_DF['pred_sum'].values)
        TEMP_DF.dropna(subset=["dir_pred_sum", "diff_pred_sum"], inplace=True)
        return TEMP_DF

    def phase_1(self):
        if self.use_pretrained_models is False:
            for (driver, input_column, folder, x_train, y_train) in zip(self.model_driver, self.input_columns_phase_1, self.model_folder_phase_1, self.x_train_phase_1, self.y_train_phase_1):
                write_model_obj_after_train(series=self.DF_TRAIN[input_column].values, 
                                            model_driver_function=driver, 
                                            dump_file=folder, 
                                            x_train=x_train, 
                                            y_train=y_train)

        # Temporary DF to hold the results of predictions in the first stage
        TEMP_DF = self.model_phase_1_predict(self.DF_VALIDATION)
        # Concatenate DF_VALIDATION and TEMP_DF
        self.DF_VALIDATION = pd.concat([self.DF_VALIDATION[LAG+1:], TEMP_DF], axis=1)

    def phase_2(self):
        if self.use_pretrained_models is False:
            write_model_obj_after_train(series=None,
                                        model_driver_function=self.ensemble_driver,
                                        dump_file=self.model_folder_phase_2,
                                        x_train=self.DF_VALIDATION[self.x_train_columns_phase_2].values, 
                                        y_train=self.DF_VALIDATION[self.y_train_column_phase_2].values)
        # Initialize temporary DF to hold the results of predictions in the second stage
        TEMP_DF = self.model_phase_1_predict(self.DF_TEST)
        # Concatenate DF_TEST and TEMP_DF
        self.DF_TEST = pd.concat([self.DF_TEST[LAG+1:], TEMP_DF], axis=1)
        # Read dumped trained RF object to make final predictions on DF_TEST
        self.DF_TEST[self.output_column_phase_2] = read_model_obj_and_pred(None, 
                                                                           f'{self.model_folder_phase_2}model', 
                                                                           self.DF_TEST[self.x_train_columns_phase_2].values, 
                                                                           loading_function=joblib.load)

    def explain(self):
        x_train=self.DF_VALIDATION[self.x_train_columns_phase_2].values
        x_test=self.DF_TEST[self.x_train_columns_phase_2].values
        y_test=self.DF_TEST[self.y_train_column_phase_2].values

        exp_pred_proba, explanation_dicts =read_model_obj_and_return_exp_pred_proba(x_train, x_test, f'{self.model_folder_phase_2}model')
        final=determine_reliable_predictions(exp_pred_proba, y_test)

        # Final outcome of the run for the data file residing in "data" folder corresponded with "DATA_DIR" global variable
        OUTPUT_DF=compute_reliability_vs_norp_tradeoff(0.50, 1, 0.001,exp_pred_proba, y_test)
        OUTPUT_DF.to_csv(f"{self.folder_result}/{self.folder_data + '_' + self.name}_OUTPUT.csv")

        # Plot for a single data set
        plt.plot(OUTPUT_DF["Reliability Levels"], OUTPUT_DF["Hitrates"], color = 'blue')
        plt.legend(loc="lower left", fontsize=8)
        plt.xlabel('Reliability level', fontsize=8)
        plt.savefig(f"{self.folder_result}/{self.folder_data + '_' + self.name}_OUTPUT.png")
        final = ['up' if x == 1 else 'down' for x in final]
        
        trades_df, metrics = simulate_trading(self.DF_TEST['price_org'].values, final, initial_balance=1000.0, trade_percent=0.1, sl_pct=0.015, tp_pct=0.02)

        acc, precision, recall, f1, roc_auc = other_metrics(y_test, exp_pred_proba[:, 1])
        metrics['Accuracy'] = acc
        metrics['Precision'] = precision
        metrics['Recall'] = recall
        metrics['F1 Score'] = f1
        metrics['ROC AUC'] = roc_auc
        
        save_metrics_to_csv(metrics, self.name, self.folder_data)
    
    def run(self, model_driver=[ann_regression_driver, ann_classifier_driver], ensemble_driver=rf_classifier_driver):
        self.decompose()
        self.prepare_data()
        self.set_mode(model_driver, ensemble_driver)
        self.phase_1()
        self.phase_2()
        self.explain()

class UpgradedModel:
    decomposition = EMD() # default decomposition  
    model_driver = [ann_regression_driver, ann_regression_driver, ann_regression_driver, ann_classifier_driver]
    def __init__(self, DATA_DIR, decomposition=None, name=None, use_pretrained_models=False):
        if decomposition:
            self.decomposition = decomposition
        
        if name:
            self.name = name
        self.DF = pd.DataFrame()
        self.use_pretrained_models = use_pretrained_models
            
        self.DATA_DIR = DATA_DIR
        self.DF = pd.DataFrame()
        self.DF['price_org'] = read_x(self.DATA_DIR)
        self.DF['price_scaled'] = read_and_scale_x(self.DATA_DIR)
        self.DF['dir_obs_price'] = determine_direction(self.DF['price_org'], 1)
        
        self.folder_data = self.DATA_DIR.split('/')[-1].split('.')[0]
        self.folder_data = self.folder_data.replace(' ', '_')
        
        self.phase_1_model_output = OUTPUT_PATH + self.name + '/models/' + self.folder_data  + '/phase_1/'
        self.phase_2_model_output = OUTPUT_PATH + self.name + '/models/' + self.folder_data  + '/phase_2/'

        # check if folder exist
        os.makedirs(self.phase_1_model_output, exist_ok=True)
        os.makedirs(self.phase_2_model_output, exist_ok=True)
        
        # create sub folders for models
        self.folder_result = OUTPUT_PATH + self.name + '/results/' + self.folder_data + '/'
        os.makedirs(self.folder_result, exist_ok=True)

    def set_mode(self, model_driver, ensemble_driver, reshape=[True, True, True]):
        self.model_driver = model_driver
        self.ensemble_driver = ensemble_driver
            
        self.input_columns_phase_1 = ['short_term', 'mid_term', 'long_term', 'imf_0']
        self.output_columns_phase_1 = ['short_score', 'mid_score', 'long_score', 'pred_imf_0_class']
        self.reshape_phase_1 = reshape + [False]
        
        self.x_train_phase_1 = [None] * 4
        self.y_train_phase_1 = [None] * 3 + [self.DF_TRAIN['dir_obs_imf_0'].values[LAG:]]

        self.model_folder_phase_1 = [f'{self.phase_1_model_output}{col}/' for col in self.output_columns_phase_1]
        
        self.output_column_phase_2 = 'final_pred'
        self.x_train_columns_phase_2 = ['diff_short_score', 'diff_mid_score', 'diff_long_score', 'pred_imf_0_class']
        self.y_train_column_phase_2 = 'dir_obs_price'
        
        self.model_folder_phase_2 = self.phase_2_model_output
        
    def decompose(self):
        imfs = self.decomposition(self.DF['price_scaled'].values)
        self.num_imfs = imfs.shape[0]

        for i in range(self.num_imfs):
            self.DF["imf_"+str(i)] = imfs[i]
        self.DF['dir_obs_imf_0']=determine_direction(self.DF['imf_0'])

        # K Means
        self.range_term = label_imf(calculate_imfs_metrics(imfs))
        for term, val in self.range_term.items():
            self.DF[term] = imfs[val['all_indices']].sum(axis=0)
            self.DF[f"diff_{term}"] = determine_difference(self.DF[term])
        
    def prepare_data(self):
        d = split_train_validation_test(self.DF)
        self.DF_TRAIN = d['train']
        self.DF_VALIDATION = d['validation']
        self.DF_TEST = d['test']

    def model_phase_1_predict(self, DF=None, save_shap = False):
        TEMP_DF = pd.DataFrame(index=DF.index[LAG:])

        for (input_column, output_column, folder, x_train_column_phase_2) in zip(self.input_columns_phase_1, self.output_columns_phase_1, self.model_folder_phase_1, self.x_train_columns_phase_2):
            file_shap_csv = None # chỉ lưu shap khi thực hiện dự đoán trên tập test
            if save_shap:
                file_shap_csv = self.folder_result + input_column + '.csv'
            pred = read_model_obj_pred_explain(series=DF[input_column].values, dumped_model_obj=f'{folder}model.keras', reshape=True, file_shap_csv= file_shap_csv, df_train=self.DF_TRAIN[input_column].values)
            pred = pred.reshape(-1)
            TEMP_DF[output_column] = np.reshape(pred, (len(pred),))
            if x_train_column_phase_2 == f'diff_{output_column}':
                TEMP_DF[x_train_column_phase_2] = determine_difference(TEMP_DF[output_column].values, 1)
        TEMP_DF.dropna(subset=self.output_columns_phase_1 + self.x_train_columns_phase_2, inplace=True)
        return TEMP_DF
    

    def phase_1(self):
        if self.use_pretrained_models is False:
            for (driver, input_column, folder, x_train, y_train, reshape) in zip(self.model_driver, self.input_columns_phase_1, self.model_folder_phase_1, self.x_train_phase_1, self.y_train_phase_1, self.reshape_phase_1):
                write_model_obj_after_train(series=self.DF_TRAIN[input_column].values, 
                                            model_driver_function=driver, 
                                            dump_file=folder, 
                                            x_train=x_train, 
                                            y_train=y_train,
                                            reshape=reshape)

        # Temporary DF to hold the results of predictions in the first stage
        TEMP_DF = self.model_phase_1_predict(self.DF_VALIDATION)
        # Concatenate DF_VALIDATION and TEMP_DF
        self.DF_VALIDATION = pd.concat([self.DF_VALIDATION[LAG+1:], TEMP_DF], axis=1)


    def phase_2(self):
        if self.use_pretrained_models is False:
            write_model_obj_after_train(series=None,
                                        model_driver_function=self.ensemble_driver,
                                        dump_file=self.model_folder_phase_2,
                                        x_train=self.DF_VALIDATION[self.x_train_columns_phase_2].values, 
                                        y_train=self.DF_VALIDATION[self.y_train_column_phase_2].values)
        # Initialize temporary DF to hold the results of predictions in the second stage
        TEMP_DF = self.model_phase_1_predict(self.DF_TEST, False)
        # Concatenate DF_TEST and TEMP_DF
        self.DF_TEST = pd.concat([self.DF_TEST[LAG+1:], TEMP_DF], axis=1)
        # Read dumped trained RF object to make final predictions on DF_TEST
        self.DF_TEST[self.output_column_phase_2] = read_model_obj_and_pred(None, 
                                                                           f'{self.model_folder_phase_2}model', 
                                                                           self.DF_TEST[self.x_train_columns_phase_2].values, 
                                                                           loading_function=joblib.load)

        # evaluate_ensemble_models(self.DF_TEST,
        #                      self.y_train_column_phase_2, 
        #                      self.output_column_phase_2, 
        #                      self.name,
        #                      self.folder_data)
    

    def explain(self):
        x_train=self.DF_VALIDATION[self.x_train_columns_phase_2].values
        x_test=self.DF_TEST[self.x_train_columns_phase_2].values
        y_test=self.DF_TEST[self.y_train_column_phase_2].values

        # SHAP
        # exp_pred_proba = read_model_obj_and_return_exp_pred_proba_use_shap(
        #     x_train=x_train, 
        #     x_test=x_test, 
        #     dumped_model_obj=f'{self.model_folder_phase_2}model', 
        #     feature_names=self.x_train_columns_phase_2, 
        #     file_shap_csv=self.folder_result + 'ensemble.csv'
        # )
        # final = determine_reliable_predictions(exp_pred_proba, y_test)

        # LIME
        exp_pred_proba, explanation_dicts =read_model_obj_and_return_exp_pred_proba(
            x_train=x_train, 
            x_test=x_test, 
            dumped_model_obj=f'{self.model_folder_phase_2}model',
            feature_names=self.x_train_columns_phase_2,
            save_dir=f"{self.folder_result}explain/"
        )
        final=determine_reliable_predictions(exp_pred_proba, y_test)
        df_explanations = pd.DataFrame(explanation_dicts)
        df_explanations.fillna(0, inplace=True)
        df_explanations.to_csv(f"{self.folder_result}/{self.folder_data + '_' + self.name}_explanations.csv", index=False)

        # Final outcome of the run for the data file residing in "data" folder corresponded with "DATA_DIR" global variable
        OUTPUT_DF=compute_reliability_vs_norp_tradeoff(0.50, 1, 0.001, exp_pred_proba, y_test)
        OUTPUT_DF.to_csv(f"{self.folder_result}/{self.folder_data + '_' + self.name}_OUTPUT.csv")

        

        # Plot for a single data set
        plt.plot(OUTPUT_DF["Reliability Levels"], OUTPUT_DF["Hitrates"], color = 'blue')
        plt.legend(loc="lower left", fontsize=8)
        plt.xlabel('Reliability level', fontsize=8)
        plt.savefig(f"{self.folder_result}/{self.folder_data + '_' + self.name}_OUTPUT.png")
        final = ['up' if x == 1 else 'down' for x in final]
        trades_df, metrics = simulate_trading(self.DF_TEST['price_org'].values, final, initial_balance=1000.0, trade_percent=0.1, sl_pct=0.015, tp_pct=0.02)

        acc, precision, recall, f1, roc_auc = other_metrics(y_test, exp_pred_proba[:, 1])
        metrics['Accuracy'] = acc
        metrics['Precision'] = precision
        metrics['Recall'] = recall
        metrics['F1 Score'] = f1
        metrics['ROC AUC'] = roc_auc
        
        save_metrics_to_csv(metrics, self.name, self.folder_data)
    
    def run(self, model_driver=[ann_regression_driver, ann_regression_driver, ann_regression_driver, ann_classifier_driver], ensemble_driver=rf_classifier_driver, reshape=[True, True, True]):
        self.decompose()
        self.prepare_data()
        self.set_mode(model_driver, ensemble_driver, reshape)
        self.phase_1()
        self.phase_2()
        self.explain()