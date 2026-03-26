import pandas as pd
import numpy as np
from random import sample
from os import listdir
from os.path import isfile, join
from xgboost import XGBRegressor  #sklearn API
import tensorflow as tf
from tensorflow import keras
# from tensorflow.keras import backend as K

import sys
sys.path.append(r'C:\PythonProjects\VSC\Investments\code')
# import utils.standard_plot_functions as spf
import utils.momentum_data_functions as mdf
import datetime
import yaml 
import warnings

class clsModelData:
    r'''
    init: 
      reads ticker_to-sector file => all tickers in order
                                     lists of tickers per sector
                                     permanent indices of each ticker

    and currently also ensures all_tris_df and vol_df exist

    then outputs (stage 1) xydf based on yamls\ data_build_cols.csv - dataframe shape (D x T, [x_cols + y_cols])

    for stage 2, start with xydf and build 4/5 D array (build as 5D, reshape to 4D for modelling)

    so better if init doesn't load up the all_tris_df needlessly?

    more flexible to have
        init:                   read ticker_to-sector
        load_stock_hist_dfs     read or create all_tris_df and vol_df 
        load_xydf               read or create xydf

    can make init load stock hist by default to maintain backwards compatibility        
    '''


    def __init__(self,output_name,fdo=None,forward_padding=20, load_stock_hist=True, load_xydf=False):

        try:
            self.scaling_df = pd.read_csv(f"C:/PythonProjects/VSC/Investments/output/{output_name}/models/{output_name}_dfxy2_scaling_v2.csv"
                                          ).set_index("name")
        except:
            print("no scaling_df found")
        '''
        how it was built....
        rm=1500
        RM=2500
        cmd.build_xydf((rm,RM))
        new_scaling_df = pd.concat([cmd.xydf.iloc[:,2:-1].mean(),cmd.xydf.iloc[:,2:-1].std()],axis=1).reset_index()
        new_scaling_df.columns=["name","mean","sd",]
        new_scaling_df.to_csv(f"C:/PythonProjects/VSC/Investments/output/{output_name}/models/{output_name}_dfxy2_scaling.csv")
        '''

        try:
            self.mktcal_relS_arr = np.load(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\models\mktcal_relS.npy")
            self.mktcal_relI_arr = np.load(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\models\mktcal_relI.npy")
        except:
            print("no mktcap_arrs found")
        self.use_mktcap_arrs = False
        self.use_simple_mktcap_arrs = False
        '''
        how it was built....
        # 138 = rel index, 139 = rel sector
        lta = np.nanmean(cmd.get_mktcap_layer(data_rows=(1743,2700),spec_row_num=139),axis=0)
        np.save(fr"C:/PythonProjects/VSC/Investments/output/tris_300SnP/models/mktcal_relS.npy",lta)
        lta = np.nanmean(cmd.get_mktcap_layer(data_rows=(1743,2700),spec_row_num=138),axis=0)
        np.save(fr"C:/PythonProjects/VSC/Investments/output/tris_300SnP/models/mktcal_relI.npy",lta)
        '''
        self.ticker_to_sector_df = pd.read_parquet(fr"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}_sector_map.parquet")
        self.ticker_to_sector_df.rename(index={'FI':'FISV'},inplace=True)
        self.ticker_to_sector_dict = self.ticker_to_sector_df["Sector"].to_dict()
        self.sector_lists_dict = self.ticker_to_sector_df.reset_index(drop=False).groupby("Sector")['Ticker'].agg(list).to_dict()
        # create dict mapping aggregate col names to index
        self.ticker_index_df = pd.read_parquet(fr"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}_ticker_index.parquet")
        self.ticker_index_df.loc[(self.ticker_index_df.Ticker=='FI'),"Ticker"] = "FISV"
        self.ticker_index_dict = self.ticker_index_df.reset_index().reset_index().set_index('Ticker')['index'].to_dict()
        self.all_tickers_in_order = list(self.ticker_to_sector_df.index)
        # self.ticker_index_dict = {}
        # for idx, name in enumerate(self.all_tris_df.columns):
        #     self.ticker_index_dict[name] = idx

        if load_stock_hist: self.load_stock_hist(output_name,fdo=fdo,forward_padding=forward_padding)
        if load_xydf: self.load_xydf()

        col_specs_df = pd.read_csv(rf'C:\PythonProjects\VSC\Investments\output\{output_name}\yamls\data_build_cols.csv')
        self.col_specs_df = col_specs_df
        self.x_col_specs_df = col_specs_df.loc[(col_specs_df.type!="y")]
        self.y_col_specs_df = col_specs_df.loc[(col_specs_df.type=="y")]
        # self.history_reqd_days = max(col_specs_df.from_start.max(), (col_specs_df.n+col_specs_df.m).max())

        self.output_name = output_name

    def load_xydf(self):
        outl=[]
        for target_year in [2021,2022,2023,2024,2025,]:
            temp_xydf = pd.read_parquet(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\processed_data\b_xy\xy_all_{target_year}.parquet")
            outl.append(temp_xydf)
        self.xydf = pd.concat(outl,axis=0)
        # create yymm col for filtering to create X/y arrays for specified time periods
        self.xydf['yymm'] = (pd.to_datetime(self.xydf['date']).dt.year-2000)*100+pd.to_datetime(self.xydf['date']).dt.month
        # quarters_arr = xydf['yymm'].unique().reshape(-1,3)
        quarters_list = list(self.xydf['yymm'].unique())
        # mask out any n/as 
        mask = ~self.xydf.isnull().any(axis=1)
        self.loaded_models = {}

        self.all_dates_list = list(self.xydf.date.unique())
        self.all_tickers_in_order = list(self.xydf.loc[(self.xydf.date==self.xydf.date.min()),"ticker"])
        self.all_dates_df = pd.DataFrame(self.all_dates_list,columns=['date'])
        self.all_dates_df['yymm'] = (pd.to_datetime(self.all_dates_df['date']).dt.year-2000)*100+pd.to_datetime(self.all_dates_df['date']).dt.month
        self.all_dates_yymm_to_mindate_dict = self.all_dates_df.groupby("yymm")["date"].min().to_dict() #first day not in x_dates used by model
        return

    def load_s1_models(self, stage1_model_nums, force_reload=True):
        if len(stage1_model_nums)==0: return stage1_model_nums

        s1model_is_keras = False
        if "s1model_is_keras" in self.s1model_params.keys(): 
            s1model_is_keras = self.s1model_params["s1model_is_keras"]

        x_col_list_col = self.s1model_params['x_cols_col']
        col_specs_df = self.col_specs_df
        col_specs_filtered = col_specs_df.loc[(col_specs_df[x_col_list_col]=='x')]
        stage1_x_cols_needed = col_specs_filtered.name.tolist()

        y_days = self.s1model_params['y_days']
        target = f'y_0_{y_days}'
        target_list = [target]

        stage1_model_type = self.stage1_model_type
        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        folder = fr"{ROOT_PATH}\{stage1_model_type}"
        stage1_files = [f for f in listdir(folder) if isfile(join(folder, f))]
        
        if "loaded_models" not in self.__dict__.keys():
            self.loaded_models = {}
        if self.stage1_model_type not in self.loaded_models.keys() or force_reload:
            model_dict = {}
            models_container = dict(MODEL_TYPE    = self.stage1_model_type,
                                    y_days        = y_days,
                                    x_cols        = stage1_x_cols_needed,
                                    target_list   = target_list,
                                    model_dict    = model_dict,
                                    # param_list_df = param_list_df,
                                    )
            self.loaded_models[self.stage1_model_type] = models_container
        else:
            model_dict = self.loaded_models[self.stage1_model_type]['model_dict']

        not_found = []
        for stage1_model_num in stage1_model_nums:
            if stage1_model_num not in model_dict.keys() or force_reload:
                if s1model_is_keras:
                    fn = f"mod{stage1_model_num}.keras"
                    if fn in stage1_files:
                        def dummy(y_true, y_pred):
                            return 1
                        model = tf.keras.models.load_model(fr"{ROOT_PATH}\{stage1_model_type}\{fn}",
                                                        custom_objects={
                                                            'Function':dummy,
                                                                        })
                        model_dict[stage1_model_num] = model
                    else:
                        not_found.append(stage1_model_num)
                else:
                    fn = f"mod{stage1_model_num}.ubj"
                    if fn in stage1_files:
                        reg = XGBRegressor()  # init model
                        reg.load_model(fr"{ROOT_PATH}\{stage1_model_type}\mod{stage1_model_num}.ubj")
                        model_dict[stage1_model_num] = reg
                    else:
                        not_found.append(stage1_model_num)

        return not_found
    
    @staticmethod
    def exponentialLoss(actual, preds, ):
        df = -actual * np.exp(-actual * preds)
        #  hess = actual*actual*np.exp(-actual * preds)
        #  df = - np.exp(-actual * preds) * np.sign(actual)
        hess = np.exp(-actual * preds)
        return df, hess
    @staticmethod
    @tf.function
    def tf_exponential(y_true,y_pred):
        v = -y_true * y_pred
        return tf.math.exp(v)

    def fit_s1_models(self, stage1_model_nums):
        if len(stage1_model_nums)==0: return

        save_ext_rows_df = False
        if "save_ext_rows_df" in self.s1model_params.keys(): 
            save_ext_rows_df = self.s1model_params["save_ext_rows_df"]
        stage_1_back_xtn_in_days = None
        if "stage_1_back_xtn_in_days" in self.s1model_params.keys(): 
            stage_1_back_xtn_in_days = self.s1model_params["stage_1_back_xtn_in_days"]
        s1model_is_keras = False
        if "s1model_is_keras" in self.s1model_params.keys(): 
            s1model_is_keras = self.s1model_params["s1model_is_keras"]
        s1model_activation = None
        if "s1model_activation" in self.s1model_params.keys(): 
            s1model_activation = self.s1model_params["s1model_activation"]
        s1model_normalise_x = False
        if "normalise_x" in self.s1model_params.keys(): 
            s1model_normalise_x = self.s1model_params["normalise_x"]
        stage1_model_type = self.stage1_model_type
        stage1_models_container = self.loaded_models[self.stage1_model_type]
        stage1_x_cols_needed = stage1_models_container['x_cols']
        # create list of x cols for model - check they are all there
        x_cols_avail = [x for x in self.xydf.columns[2:] if x[0] != "y"]
        stage1_x_cols = [x for x in x_cols_avail if x in stage1_x_cols_needed]
        assert len(stage1_x_cols) == len(stage1_x_cols_needed)
        self.stage1_x_cols = stage1_x_cols

        stage1_target_list = stage1_models_container['target_list']

        s1model_params = self.s1model_params
        if s1model_params['loss_fn'] == 'exponential_loss':
            loss_fn=self.exponentialLoss
        # y_days = s1model_params['y_days']
        # target = f'y_0_{y_days}'
        # target_list = [target]
        subtract_mean = s1model_params['subtract_mean']
        use_sign_of_y = s1model_params['use_sign_of_y']
        s1model_tanh_y_scaler = None
        if "tanh_y_scaler" in self.s1model_params.keys(): 
            s1model_tanh_y_scaler = self.s1model_params["tanh_y_scaler"]

        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        folder = fr"{ROOT_PATH}\{stage1_model_type}"
        all_dates_df = self.all_dates_df
        for stage1_model_num in stage1_model_nums:
            print(stage1_model_num)
            stage1_training_block_dates = all_dates_df.loc[(all_dates_df.stage1_training_block==stage1_model_num),'trading_day'].to_list()
            if stage_1_back_xtn_in_days:
                stage1_training_start_index = all_dates_df.loc[(all_dates_df.stage1_training_block==stage1_model_num),'index'].min()
                stage1_training_end_index = all_dates_df.loc[(all_dates_df.stage1_training_block==stage1_model_num),'index'].max()
                stage1_training_block_dates = all_dates_df.loc[
                    (all_dates_df['index']>=stage1_training_start_index-stage_1_back_xtn_in_days) & 
                    (all_dates_df['index']<=stage1_training_end_index),'trading_day'].to_list()
            if save_ext_rows_df:
                outl = []
                xydf_part = self.xydf.loc[(self.xydf['trading_day'].isin(stage1_training_block_dates))]
                for col_name in ['LTdir_10_0.5_200','absdiff_200']:
                    zz = xydf_part[["ticker","date",col_name]].groupby(["date","ticker"])[col_name].sum().unstack().mean()
                    zz2 = pd.DataFrame(zz,columns=[col_name])
                    zz2[col_name] = mdf.get_final_row_ranks(zz2[col_name].values.reshape(1,-1))*100
                    outl.append(zz2)
                zz = pd.concat(outl,axis=1).fillna(50)
                extended_rows_df = zz
                extended_rows_fn = f"ext_rows_df_{stage1_model_num}.parquet"
                extended_rows_df.to_parquet(fr"{folder}\{extended_rows_fn}")

            X_train = self.xydf.loc[(self.xydf_mask) & (self.xydf['trading_day'].isin(stage1_training_block_dates)), stage1_x_cols]
            if s1model_normalise_x:
                mean = self.scaling_df.loc[stage1_x_cols,'mean'].values
                X_train -= mean.reshape(1,-1)
                sd = self.scaling_df.loc[stage1_x_cols,'sd'].values
                X_train /= sd.reshape(1,-1)
            y_train = self.xydf.loc[(self.xydf_mask) & (self.xydf['trading_day'].isin(stage1_training_block_dates)), stage1_target_list].copy()
            if subtract_mean: y_train = y_train - y_train.mean()
            if use_sign_of_y: y_train = np.sign(y_train)
            if s1model_tanh_y_scaler: y_train = np.tanh(s1model_tanh_y_scaler*y_train)/s1model_tanh_y_scaler

            if not s1model_is_keras:
                reg = XGBRegressor(**s1model_params['model_init_params'])
                reg.fit(X_train, y_train, verbose=True,) #verbose only outputs if there is an eval set
                reg.save_model(fr"{ROOT_PATH}\{stage1_model_type}\mod{stage1_model_num}.ubj")
                stage1_models_container['model_dict'][stage1_model_num] = reg
            else:
                model_params = s1model_params
                optimizer_params = model_params['optimizer']['params'].copy()
                epochs = model_params['epochs']
                batch_size=model_params['batch_size']
                if "decay_rate" in model_params.keys():
                    decay_rate=model_params['decay_rate']
                    initial_learning_rate = optimizer_params['learning_rate']
                    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
                        initial_learning_rate/10,
                        decay_steps=1,
                        decay_rate=decay_rate,
                        staircase=True)
                    optimizer_params['learning_rate'] = lr_schedule

                drop_out_rate = model_params['drop_out_rate']
                loss_fn = 'huber'
                if "loss_fn" in model_params.keys(): loss_fn = model_params['loss_fn']
                if loss_fn == 'tf_exponential': loss_fn=self.tf_exponential
                loss_name='not cossim!'
                if loss_name=='cossim':
                    loss_fn = keras.losses.CosineSimilarity(
                        axis=-2, reduction="sum_over_batch_size", name="cosine_similarity", dtype=None
                    )
                else: 
                    loss_name=loss_fn
                if loss_name == "mean_absolute_error": loss_name = "mae"

                if  model_params['optimizer']['name'] == "AdamOpt":
                    model_opt = tf.keras.optimizers.Adam(**optimizer_params)
                else:
                    model_opt = tf.keras.optimizers.SGD(**optimizer_params)

                #             metrics=[recall0,precision0,f1_0, num_picks, recall10, precision10, f1_10, top1rtn, top10rtn, tfcos_sim_3d,'cosine_similarity','mean_absolute_error','mean_squared_error']
                #             #metrics=['cosine_similarity','mean_absolute_error','mean_squared_error']
                num_features = X_train.shape[1]
                rs = model_params['rs']
                metrics=['mean_absolute_error','mean_squared_error']  #,top1rtn]
                model = mdf.get_dense_model(num_features,  model_params['shape'], 
                                            random_seed=106+rs+ model_params['random_base'],
                                            optimizer=model_opt,
                                            activation=s1model_activation,
                                            loss=loss_fn,
                                            drop_out_rate=drop_out_rate,
                                            metrics=[])   # metrics set at compile 


                callbacks = []

                SGD_toggle = 1
                for prelim_SGD_list_srce in [[]]: #[[100,200,100]]: #,[100]]: #[-100,None,50,100]:                     #12
                    prelim_SGD_list = [x for x in prelim_SGD_list_srce]
                if len(prelim_SGD_list)==0: prelim_SGD="None"
                train_x = X_train
                train_y = y_train
                while len(prelim_SGD_list)>0:
                    prelim_SGD = prelim_SGD_list.pop()
                    prelim_e = np.abs(prelim_SGD)
                    if SGD_toggle == 1:
                        prelim_optimizer=tf.keras.optimizers.SGD(learning_rate = 0.025)
                        if prelim_SGD > 0: 
                            prelim_optimizer=tf.keras.optimizers.SGD(learning_rate = 0.025, momentum = 0.9, nesterov = True)
                    else:
                        prelim_optimizer = tf.keras.optimizers.Adam(**optimizer_params)
                    model.compile(loss= loss_fn,optimizer=prelim_optimizer,metrics=metrics,) 
                    historyx = model.fit(train_x, train_y, epochs=prelim_e, verbose=0, 
                                         batch_size=batch_size,
                                         callbacks=[],
                                        #  validation_data=(test_x,test_y),
                                         )
                    SGD_toggle = 1 - SGD_toggle

                model.compile(loss= loss_fn,optimizer=model_opt,metrics=metrics,) 
                historyx = model.fit(train_x, train_y, 
                                     epochs=epochs, 
                                     verbose=0, 
                                     batch_size=batch_size,
                                     callbacks=callbacks,
                                    #  validation_data=(test_x,test_y),
                                     )
                fn = f"mod{stage1_model_num}.keras"
                model.save(fr"{folder}\{fn}")
                stage1_models_container['model_dict'][stage1_model_num] = model

        return 

    def load_s2_models(self, stage2_model_nums, just_create_empty_container=False):
        if len(stage2_model_nums)==0: return stage2_model_nums

        if "loaded_models" not in self.__dict__.keys():
            self.loaded_models = {}

        STAGE2_MODEL_TYPE = self.stage2_model_type
        if STAGE2_MODEL_TYPE not in self.loaded_models.keys() or just_create_empty_container:
            stage2_models_container = dict(
                                            model_dict    = {},
                                            )
            self.loaded_models[STAGE2_MODEL_TYPE] = stage2_models_container
            if just_create_empty_container: return stage2_model_nums

        stage2_models_container = self.loaded_models[STAGE2_MODEL_TYPE] 

        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        folder = fr"{ROOT_PATH}\{STAGE2_MODEL_TYPE}"
        stage2_files = [f for f in listdir(folder) if isfile(join(folder, f))]
        
        not_found = []
        for stage2_model_num in stage2_model_nums:
            fn2 = f"mod{stage2_model_num}.keras"
            if fn2 in stage2_files:
                def dummy(y_true, y_pred):
                    return 1
                model = tf.keras.models.load_model(fr"{folder}\{fn2}", 
                                                custom_objects={
                                                    'Function':dummy,
                                                                })
                stage2_models_container['model_dict'][stage2_model_num] = model
            else:
                not_found.append(stage2_model_num)
        return not_found

    def fit_s2_models(self, stage2_model_nums,save_as=False,use_RAM_model=False):
        if len(stage2_model_nums)==0: return

        stage2_model_type = self.stage2_model_type  # set_comb
        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        folder = fr"{ROOT_PATH}\{stage2_model_type}"
        stage2_models_container = self.loaded_models[self.stage2_model_type]
        combiner_params = self.combiner_params
        stage1_model_type = self.stage1_model_type
        MM = combiner_params['num_models_at_a_time']
        RTN_THRESHOLD = combiner_params['rtn_threshold']
        DAYS_BACK = combiner_params['days_back']
        STAGE_2_LEN_IN_DAYS = combiner_params['stage_2_len_in_days']
        num_models_at_a_time = combiner_params['num_models_at_a_time']

        for stage2_model_num in stage2_model_nums:
            if not use_RAM_model: print(f"starting to fit {stage2_model_num}")
            stage2_training_block_dates = self.all_dates_df.loc[
                (self.all_dates_df.stage2_training_block==stage2_model_num),'trading_day'].to_list()
            end_date = stage2_training_block_dates[-1]

            # stage1_latest_valid_model_list = list(self.all_dates_df.loc[
            #     (self.all_dates_df.stage2_training_block==stage2_model_num),'stage1_latest_valid_model'].unique())
            # assert len(stage1_latest_valid_model_list) == 1
            # stage1_latest_valid_model = stage1_latest_valid_model_list[0]
            stage1_latest_valid_model = self.s2_model_num_to_latest_s1_model_dict[stage2_model_num]
            stage1_model_nums = [int(stage1_latest_valid_model)-x for x in range(num_models_at_a_time)][::-1]

            epochs = combiner_params['epochs']
            verbose= combiner_params['verbose']
            random_seed= combiner_params['random_seed']
            activation = combiner_params['activation']
            batch_size=combiner_params['batch_size']
            ext_row_cut_points = [-1,25,75,100]
            if 'ext_row_cut_points' in combiner_params.keys():
                ext_row_cut_points = combiner_params['ext_row_cut_points']
            ''' deal with extended rows'''
            extended_rows_list=self.combiner_fields_df.loc[(self.combiner_fields_df.type=="row")&
                                                         (self.combiner_fields_df.idx > 2),"value"].to_list()
            if len(extended_rows_list)==0:
                extended_rows_dict = {}
            else:
                extended_rows_dict = {}
                stage1_folder = fr"{ROOT_PATH}\{stage1_model_type}"
                extended_rows_fn = f"ext_rows_df_{stage1_latest_valid_model}.parquet"
                extended_rows_df = pd.read_parquet(fr"{stage1_folder}\{extended_rows_fn}")
                zz = extended_rows_df
                for col_name in extended_rows_list:
                    zz['bins'] = pd.cut(zz[col_name], bins=ext_row_cut_points)  # min rank is 0, 100 doesn't happen , right=False would do??
                    extended_rows_dict[col_name] = (
                    zz.reset_index(drop=False).groupby('bins', observed=True)['ticker'].agg(list).to_dict())
                self.extended_rows_dict = extended_rows_dict

            arr_X_4D, arr_y_2D, max_y_limit_for_final_model = self.get_stage2_data(
                                        stage1_model_type, MM, self.combiner_fields_df, 
                                        end_date, STAGE_2_LEN_IN_DAYS, DAYS_BACK, 
                                        RTN_THRESHOLD, stage1_model_nums, 
                                        extended_rows_dict = extended_rows_dict,)
            stage2_y_days = combiner_params['stage2_y_days']
            stage2_target = f'y_0_{stage2_y_days}'
            stage2_target_list = [stage2_target]
            TT = len(self.all_tickers_in_order)
            arr_y_2D = self.xy_preds[stage2_target_list].values.reshape((-1,TT,1))[DAYS_BACK:,:,:].reshape((-1,1))

            if save_as:
                self.xy_preds.to_parquet(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\models\{stage2_model_type}\{save_as}_xy_preds.parquet")
                np.save(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\models\{stage2_model_type}\{save_as}_arr_X_4D.npy",arr_X_4D)
                np.save(fr"C:\PythonProjects\VSC\Investments\output\tris_300SnP\models\{stage2_model_type}\{save_as}_arr_y_2D.npy",arr_y_2D)
                return
            
            mask = np.logical_and(
                        np.isnan(arr_X_4D).reshape((arr_X_4D.shape[0],-1)).sum(axis=-1)==0,
                        np.isnan(arr_y_2D).reshape((arr_X_4D.shape[0],-1)).sum(axis=-1)==0,
                        )
            train_x, train_y = arr_X_4D[mask], arr_y_2D[mask]
            # stage2_tanh_y_scaler
            stage2_tanh_y_scaler = None
            if "stage2_tanh_y_scaler" in combiner_params.keys(): 
                stage2_tanh_y_scaler = combiner_params["stage2_tanh_y_scaler"]
            if stage2_tanh_y_scaler: train_y = np.tanh(stage2_tanh_y_scaler*train_y)/stage2_tanh_y_scaler

            '''
            horror - want to start from previous model, not always create one from scratch
            '''
            first_time_round = len(stage2_models_container['model_dict'].keys()) == 0
            if first_time_round:
                if not use_RAM_model: print(f"first time round - start from scratch")
                initial_epoch=0
                num_features = combiner_params['num_features']
                layer_sizes = []
                model = self.get_uncompiled_combo_model(arr_X_4D, num_features, 
                                                layer_sizes = [num_models_at_a_time, len(extended_rows_list)+3], 
                                                random_seed=random_seed, 
                                                #    drop_out_rate=None, 
                                                activation=activation, 
                                                #    loss= 'huber', 
                                                #    optimizer=tf.keras.optimizers.SGD(learning_rate=0.02), 
                                                #    metrics=[],
                                                )

                callbacks = []
                # first_time_round = False
            else:
                if use_RAM_model:
                    model = stage2_models_container['model_dict'][stage2_model_num-1] 
                else:
                    fn2_prev = f"mod{stage2_model_num-1}.keras"
                    print(f"load previous model {stage2_model_num-1}")
                    def dummy(y_true, y_pred):
                        return 1
                    model = tf.keras.models.load_model(fr"{folder}\{fn2_prev}", 
                                                    custom_objects={
                                                        'Function':dummy,
                                                                    })

            loss_fn= combiner_params['loss_fn']
            if loss_fn == 'tf_exponential': loss_fn=self.tf_exponential
            # optimizer=tf.keras.optimizers.SGD(learning_rate=0.02)
            # optimizer = tf.keras.optimizers.Adam(learning_rate=0.02)
            if  combiner_params['optimizer']['name'] == "AdamOpt":
                model_opt = tf.keras.optimizers.Adam(**combiner_params['optimizer']['params'])
            else:
                model_opt = tf.keras.optimizers.SGD(**combiner_params['optimizer']['params'])

            metrics=['mean_absolute_error','mean_squared_error']  #,top1rtn]
            model.compile(loss= loss_fn,optimizer=model_opt,metrics=metrics,) 

            historyx = model.fit(train_x, train_y, 
                                # initial_epoch=initial_epoch,
                                # epochs=initial_epoch+epochs, 
                                epochs=epochs, 
                                verbose=verbose, 
                                batch_size=batch_size,
                                # callbacks=callbacks,
                                # validation_data=(test_x,test_y)
                                )

            fn2 = f"mod{stage2_model_num}.keras"
            if not use_RAM_model: model.save(fr"{folder}\{fn2}")

            stage2_models_container['model_dict'][stage2_model_num] = model
        return 
    
    def update_preds_history_df(self, todays_date, earliest_date, truncate_to_row_count_of=500, 
                                repredict_last_row_count_of=10):
        # check if file exists
        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        folder = fr"{ROOT_PATH}\{self.stage2_model_type}"
        stage2_files = [f for f in listdir(folder) if isfile(join(folder, f))]
        fn = f"preds_df.parquet"
        if fn in stage2_files:
            self.preds_df = pd.read_parquet(fr"{folder}\{fn}")
            self.preds_df = self.preds_df.iloc[:-repredict_last_row_count_of]
        else:
            self.preds_df = pd.DataFrame(columns=self.all_tickers_in_order)
        if len(self.preds_df)>0:
            earliest_date = list(self.preds_df.index)[-1]

        all_dates_df_to_pred = self.all_dates_df.loc[(self.all_dates_df.trading_day<=todays_date) & 
                                                   (self.all_dates_df.trading_day>earliest_date)]
        dates_to_pred_series = all_dates_df_to_pred.groupby("stage2_latest_valid_model"
                                                            ,group_keys=False)["trading_day"].apply(list)
        outl = [self.preds_df]
        for index, date_list in dates_to_pred_series.items():
            print(index, date_list)
            final_date = date_list[-1]
            days_of_preds = len(date_list)
            preds = self.get_preds(final_date, days_of_preds=days_of_preds)
            df1 = pd.DataFrame(preds.reshape(days_of_preds,-1),columns=self.all_tickers_in_order,
                               index=date_list)
            outl.append(df1)
        self.preds_df = pd.concat(outl,axis=0)
        if truncate_to_row_count_of:
            self.preds_df = self.preds_df.iloc[-truncate_to_row_count_of:]
        self.preds_df.to_parquet(fr"{folder}\{fn}")

        return 
    
    def get_preds(self, todays_date, return_y = False, stage2_latest_valid_model=None
                  , stage2_latest_valid_model_max=None, dont_really_need_preds=False
                  , use_RAM_model=False, days_of_preds = 1):
        if stage2_latest_valid_model:
            stage1_latest_valid_model = self.s2_model_num_to_latest_s1_model_dict[stage2_latest_valid_model]
        else:
            all_dates_df_row = self.all_dates_df.loc[(self.all_dates_df.trading_day==todays_date)].iloc[0]
            stage1_latest_valid_model = all_dates_df_row['stage1_latest_valid_model']
            stage2_latest_valid_model = all_dates_df_row['stage2_latest_valid_model']
            if stage2_latest_valid_model_max:
                if stage2_latest_valid_model > stage2_latest_valid_model_max:
                    stage2_latest_valid_model = stage2_latest_valid_model_max
                    stage1_latest_valid_model = self.s2_model_num_to_latest_s1_model_dict[stage2_latest_valid_model]

        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        stage1_model_type = self.stage1_model_type

        combiner_params = self.combiner_params
        stage2_look_forward = combiner_params['stage2_y_days']
        num_models_at_a_time = combiner_params['num_models_at_a_time']
        stage1_model_nums = [int(stage1_latest_valid_model)-x for x in range(num_models_at_a_time)][::-1]
        stage2_model_num = int(stage2_latest_valid_model)
        if stage2_model_num not in self.loaded_models[self.stage2_model_type]['model_dict'].keys():
            # need to fit model!
            self.fit_s2_models([stage2_model_num],use_RAM_model=use_RAM_model)
        if dont_really_need_preds: return

        DAYS_BACK = combiner_params['days_back']
        # STAGE_2_LEN_IN_DAYS = combiner_params['stage_2_len_in_days']
        RTN_THRESHOLD = combiner_params['rtn_threshold']
        MM = combiner_params['num_models_at_a_time']
        ''' deal with extended rows'''
        ext_row_cut_points = [-1,25,75,100]
        if 'ext_row_cut_points' in combiner_params.keys():
            ext_row_cut_points = combiner_params['ext_row_cut_points']
        extended_rows_list=self.combiner_fields_df.loc[(self.combiner_fields_df.type=="row")&
                                                        (self.combiner_fields_df.idx > 2),"value"].to_list()
        if len(extended_rows_list)==0:
            extended_rows_dict = {}
        else:
            extended_rows_dict = {}
            stage1_folder = fr"{ROOT_PATH}\{stage1_model_type}"
            extended_rows_fn = f"ext_rows_df_{int(stage1_latest_valid_model)}.parquet"
            extended_rows_df = pd.read_parquet(fr"{stage1_folder}\{extended_rows_fn}")
            zz = extended_rows_df
            for col_name in extended_rows_list:


                zz['bins'] = pd.cut(zz[col_name], bins=ext_row_cut_points)  # min rank is 0, 100 doesn't happen , right=False would do??
                extended_rows_dict[col_name] = (
                zz.reset_index(drop=False).groupby('bins',observed=True)['ticker'].agg(list).to_dict())
        # get preds
        arr_X_4D, arr_y_2D, dummy = self.get_stage2_data(self.stage1_model_type, MM, self.combiner_fields_df, 
                                    todays_date, days_of_preds, DAYS_BACK, 
                                    RTN_THRESHOLD, stage1_model_nums,
                                    extended_rows_dict = extended_rows_dict,
                                    # stage1_max_y_limit = max_y_limit_for_final_model,
                                    )
        stage2_y_days = combiner_params['stage2_y_days']
        stage2_target = f'y_0_{stage2_y_days}'
        stage2_target_list = [stage2_target]
        TT = len(self.all_tickers_in_order)
        arr_y_2D = self.xy_preds[stage2_target_list].values.reshape((-1,TT,1))[DAYS_BACK:,:,:].reshape((-1,1))

        stage2_models_container = self.loaded_models[self.stage2_model_type]
        model = stage2_models_container['model_dict'][stage2_model_num] 
        self.arr_X_4D = arr_X_4D
        preds = np.array(model(arr_X_4D))
        if return_y: return preds, arr_y_2D
        return preds

    def load_xgb_models(self, MODEL_TYPE, ROOT_PATH):
        # 1 we know this is an xgb model - read params for defining and fitting the model
        with open(fr"{ROOT_PATH}\{MODEL_TYPE}\model_spec.yml", 'r') as f:
            model_params_dict = yaml.safe_load(f)
        model_params = model_params_dict[MODEL_TYPE]
        # 2 read csv setting out time periods to be fitted to 
        param_list_df = pd.read_csv(fr"{ROOT_PATH}\{MODEL_TYPE}\param_list.csv")
        # 3 read list of all available X cols and filter down to those used by MODEL_TYPE
        col_specs_df = pd.read_csv(r'C:\PythonProjects\VSC\Investments\output\tris_300SnP\yamls\data_build_cols.csv')
        col_specs_filtered = col_specs_df.loc[(col_specs_df[MODEL_TYPE]=='x')]
        x_cols_needed = col_specs_filtered.name.tolist()
        # create list of x cols for model - check they are all there
        x_cols_avail = [x for x in self.xydf.columns[2:] if x[0] != "y"]
        x_cols = [x for x in x_cols_avail if x in x_cols_needed]
        assert len(x_cols) == len(x_cols_needed)
        y_days = model_params['y_days']
        target = f'y_0_{y_days}'
        target_list = [target]

        param_list_df['first_date_not_in_x'] = param_list_df['end'].map(self.all_dates_yymm_to_mindate_dict)
        x_date_indices = [self.all_dates_list.index(x) if x in self.all_dates_list else np.nan 
                          for x in param_list_df['first_date_not_in_x']]
        param_list_df['max_y_date'] = [self.all_dates_list[x+y_days-1] if x+y_days-1 < len(self.all_dates_list) else np.nan 
                                       for x in x_date_indices]

        model_dict = {}
        from xgboost import XGBRegressor  #sklearn API
        for idx, row in param_list_df.iterrows():
            reg = XGBRegressor()  # init model
            reg.load_model(fr"{ROOT_PATH}\{MODEL_TYPE}\mod{row.model_num}.ubj")
            model_dict[row.model_num] = reg
        models_container = dict(MODEL_TYPE    = MODEL_TYPE,
                                y_days        = y_days,
                                x_cols        = x_cols,
                                target_list   = target_list,
                                model_dict    = model_dict,
                                param_list_df = param_list_df,
                                )
        self.loaded_models[MODEL_TYPE] = models_container
        return

    def get_stage2_data(self, MODEL_TYPE, MM, combiner_fields_df, 
                        END_DATE, STAGE_2_LEN_IN_DAYS, DAYS_BACK, RTN_THRESHOLD, 
                        stage1_model_nums,  
                        stage1_max_y_limit = None,
                        extended_rows_dict = {}):
        ''' v4 of this script created to introduce day by day construction of 5D array below...'''
        combiner_rows_df=combiner_fields_df.loc[(combiner_fields_df.type=="row")].copy()
        combiner_cols_df=combiner_fields_df.loc[(combiner_fields_df.type=="col")].copy()
        NUM_SCOPE=combiner_rows_df.idx.max()+1
        NUM_MEASURE=combiner_cols_df.idx.max()+1

        self.all_dates_list = self.all_dates_df.trading_day.to_list()
        ''' eg if index of END_DATE is 104 and STAGE_2_LEN_IN_DAYS = 5, want preds for 100-104 incl
               also pred 100 will be based on avg performance over 80-99 (DAYS_BACK=20), so date_for_pred_array should run 80 to 104 incl
            this does [104+1-5-20:105] = [80:105] which is correct   
        '''
        dates_for_pred_array = self.all_dates_list[(self.all_dates_list.index(END_DATE)+1-STAGE_2_LEN_IN_DAYS-DAYS_BACK)
                                                :(self.all_dates_list.index(END_DATE)+1)]
        self.dates_for_pred_array = dates_for_pred_array
        max_y_limit_for_final_model = dates_for_pred_array[0]
        if stage1_max_y_limit: max_y_limit_for_final_model = stage1_max_y_limit
        DD_XTN = len(dates_for_pred_array)
        DD = DD_XTN - DAYS_BACK
        TT = len(self.all_tickers_in_order)

        models_container = self.loaded_models[MODEL_TYPE] 
        # param_list_df = models_container['param_list_df']    NOT v2
        y_days        = models_container['y_days']
        x_cols        = models_container['x_cols']
        target_list   = models_container['target_list']
        model_dict    = models_container['model_dict']

        s1model_is_keras = False
        if "s1model_is_keras" in self.s1model_params.keys(): 
            s1model_is_keras = self.s1model_params["s1model_is_keras"]
        s1model_normalise_x = False
        if "normalise_x" in self.s1model_params.keys(): 
            s1model_normalise_x = self.s1model_params["normalise_x"]

        xydf = self.xydf
        # param_list_in_scope = param_list_df.loc[(param_list_df.max_y_date<max_y_limit_for_final_model)][:MM].reset_index()
        xy_preds = xydf.loc[(xydf.date.isin(dates_for_pred_array))].copy()
        xy_preds["y_0_0"] = np.nan
        all_y_cols = [f"y_0_{nn}" for nn in range(y_days+1) ]
        y_raw_arr = xy_preds[all_y_cols].values.reshape(-1,TT,len(all_y_cols))
        y_arr = y_raw_arr[:, :, y_days] #default is full value - will get overwritten below
        # xy_preds['Y'] = xy_preds[target_list[0]]
        ''' problem: when looping through the DD days (there are STAGE_2_LEN_IN_DAYS of them)
            and measuring performance of stage 1 models over recent days (there are DAYS_BACK of these plus the DD day itself)
            performance should only be measured using information available by end of the DD day in question (called pred day below)
            so if the index of the DDs runs from 100 to 104 inclusive, when building scores for day 102 we can only use closing 
            prices for day 102 or previous - ie performance of day 101 should be measured against y1, 100 against y2 etc..
            and performance of day 102 itself cannot be measured at all

            xydf and Xtrain are ordered date then ticker (rows), and xcol_type (cols)
            y has (say) 5 cols - y1->y5
            could reshape to y_raw[date, ticker, y_days]
            then y_array for pred day 102 would be [:, :, 5]  (assumes target is 5 days)
            except y_array[102, :] = y_raw[102, : 0] (=np.nan)
                   y_array[101, :] = y_raw[101, : 1] 
                   y_array[100, :] = y_raw[100, : 2] 
                   y_array[ 99, :] = y_raw[ 99, : 3] 
                   y_array[ 98, :] = y_raw[ 98, : 4] 
        '''
        # for nn in range (2, y_days+1):
        #     date_nn = dates_for_pred_array[-nn]
        #     xy_preds.loc[(xy_preds.date==date_nn),'Y'] = xydf.loc[(xydf.date==date_nn),f"y_0_{nn-1}"]
        # xy_preds.loc[(xy_preds.date==dates_for_pred_array[-1]),'Y'] = np.nan
        arr_preds = np.zeros((DD_XTN * TT, MM), 'float16')
        for idx, stage1_model_num in enumerate(stage1_model_nums):       #param_list_in_scope.iterrows():

            X_train = xy_preds[x_cols]
            if s1model_normalise_x:
                mean = self.scaling_df.loc[x_cols,'mean'].values
                X_train -= mean.reshape(1,-1)
                sd = self.scaling_df.loc[x_cols,'sd'].values
                X_train /= sd.reshape(1,-1)
            if s1model_is_keras:
                model = model_dict[stage1_model_num]                         
                arr_preds[:, idx] = np.array(model(X_train)).reshape(-1)
            else:
                reg = model_dict[stage1_model_num]                         #v2 change
                arr_preds[:, idx] = reg.predict(X_train)
        assert xy_preds.shape[0] == DD_XTN * TT
        assert len(xydf.ticker.unique()) * len(xydf.date.unique()) == len(xydf)

        arr_X_5D = np.zeros((DD, TT, MM, NUM_SCOPE, NUM_MEASURE), 'float16')
        for col_num, col in combiner_cols_df.iterrows():
            col_num = col.idx
            if col.value == 'pred' : 
                current_scores_array = arr_preds                                         # [(D,T) , M]
                for row_num, row in combiner_rows_df.iterrows():
                    row_num = row.idx
                    if row.value == 'stock':
                        arr_preds_D_T_M = current_scores_array.reshape((-1,TT,MM))[DAYS_BACK:,:,:]   #.reshape((-1,MM))
                        arr_X_5D[:,:,:,row_num,col_num] = arr_preds_D_T_M
                    if row.value == 'index':   # as above but average over "ticker" dimension
                        arr_X_5D[:,:,:,row_num,col_num] = np.nanmean(arr_preds_D_T_M,axis=1).reshape((DD,1,MM))
                    if row.value == 'sector':   # as above but average over "ticker" dimension
                        for sector in self.sector_lists_dict.keys():
                            tickers_in_sector = self.sector_lists_dict[sector]
                            indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                            arr_sector = np.nanmean(arr_preds_D_T_M[:,indices_of_tickers_in_sector,:],axis=1)   #[D-20,M]
                            for t in indices_of_tickers_in_sector:
                                arr_X_5D[:,t,:,row_num,col_num] = arr_sector
                    if row_num> 2:
                        extended_lists_dict = extended_rows_dict[row.value]
                        for sector in extended_lists_dict.keys(): #sector now in air quotes
                            tickers_in_sector = extended_lists_dict[sector]
                            indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                            arr_sector = np.nanmean(arr_preds_D_T_M[:,indices_of_tickers_in_sector,:],axis=1)   #[D-20,M]
                            for t in indices_of_tickers_in_sector:
                                arr_X_5D[:,t,:,row_num,col_num] = arr_sector
            else:
                # not pred - loop DD
                for days_before_final_pred_day in range(STAGE_2_LEN_IN_DAYS):
                    '''
                        except y_array[102, :] = y_raw[102, : 0] (=np.nan)
                            y_array[101, :] = y_raw[101, : 1] 
                            y_array[100, :] = y_raw[100, : 2] 
                            y_array[ 99, :] = y_raw[ 99, : 3] 
                            y_array[ 98, :] = y_raw[ 98, : 4] 
                    '''
                    # for nn in range (2, y_days+1):
                    #     date_nn = dates_for_pred_array[-nn]
                    #     xy_preds.loc[(xy_preds.date==date_nn),'Y'] = xydf.loc[(xydf.date==date_nn),f"y_0_{nn-1}"]
                    # xy_preds.loc[(xy_preds.date==dates_for_pred_array[-1]),'Y'] = np.nan
                    for y_days_unavailable in range(y_days):
                        # y_arr[-1] is for final pred date (END_DATE)
                        # we are currently constructing data for the pred days_before_final_pred_day earlier
                        # ie y_arr[-1-days_before_final_pred_day]
                        # so need to loop y_arr[-1-days_before_final_pred_day] to 
                        #                 y_arr[-1-days_before_final_pred_day -y_days_unavailable]
                        day_to_adj = -1 -days_before_final_pred_day -y_days_unavailable
                        y_arr[day_to_adj, :] = y_raw_arr[day_to_adj, :, y_days_unavailable] 
                    y_arr_long = y_arr.reshape(-1,1)

                    if col.value == 'mae'  : current_scores_array = np.abs(arr_preds - y_arr_long)  # [(D,T) , M]
                    if col.value == 'rtn'  : current_scores_array = (
                                     np.where(arr_preds> RTN_THRESHOLD, y_arr_long, 0)        
                                    +np.where(arr_preds<-RTN_THRESHOLD,-y_arr_long, 0))        # [(D,T) , M]
                    for row_num, row in combiner_rows_df.iterrows():
                        row_num = row.idx
                        if row.value == 'stock':
                            # fuck!! :)
                            #                                           [D,T,M]        [M,T,D]            [M,T,D] summed over D
                            arr_cumsum = np.empty((MM,TT,DD_XTN+1), dtype=current_scores_array.dtype)
                            np.cumsum(current_scores_array.reshape((DD_XTN,-1,MM)).transpose((2,1,0)),axis=-1,out=arr_cumsum[:,:,1:])
                            arr_cumsum[:,:,:1] = 0
                            # shorten_stage1_y_for_averaging = False
                            # if "shorten_stage1_y_for_averaging" in self.combiner_params.keys():
                            #     shorten_stage1_y_for_averaging = self.combiner_params["shorten_stage1_y_for_averaging"]
                            # if shorten_stage1_y_for_averaging:
                            #     arr_cumsum = arr_cumsum[:, :, :-1]
                            #     avg_period = DAYS_BACK-1
                            # else:
                            #     arr_cumsum = arr_cumsum[:, :, :-y_days]
                            #     avg_period = DAYS_BACK-y_days
                            avg_period = DAYS_BACK  # why the -1???
                            assert avg_period > 0
                            # this shortens by avg_period days - instead specify one D value, and assert following cumsum entry is nan
                            arr_rolling_avg = (arr_cumsum[:, :, avg_period:] - arr_cumsum[:, :, :-avg_period]) / avg_period  #[M, T, D-20] 
                            # arr_X_5D[:,:,:,row_num,col_num] = arr_rolling_avg.transpose((2,1,0)) #.reshape((-1,MM))
                            self.arr_rolling_avg = arr_rolling_avg
                            self.arr_cumsum = arr_cumsum
                            self.current_scores_array = current_scores_array
                            self.days_before_final_pred_day = days_before_final_pred_day
                            self.col = col
                            self.arr_preds = arr_preds
                            self.y_arr_long = y_arr_long
                            if col.value == 'mae'  :
                                assert np.isnan(arr_rolling_avg.transpose((2,1,0))[-1-days_before_final_pred_day]).all()
                            arr_X_5D[-1-days_before_final_pred_day,:,:,row_num,col_num] = (
                                arr_rolling_avg.transpose((2,1,0))[-1-days_before_final_pred_day-1]) #sic 2 -1s!!
                            
                        if row.value == 'index':   # as above but average over "ticker" dimension
                            warnings.filterwarnings(action='ignore', message='Mean of empty slice')
                            arr_rolling_avg_index = np.nanmean(arr_rolling_avg, axis=1)        #[M, D-20]   #!!!!
                            warnings.filterwarnings(action='default', message='Mean of empty slice')
                            # arr_X_5D[:,:,:,row_num,col_num] = arr_rolling_avg_index.transpose((1,0)).reshape((DD,1,MM))
                            if col.value == 'mae'  :
                                assert np.isnan(arr_rolling_avg_index.transpose((1,0)).reshape((DD+1,1,MM))[-1-days_before_final_pred_day]).all()
                            arr_X_5D[-1-days_before_final_pred_day,:,:,row_num,col_num] = (
                                #                        [D-20,M]          [D-20,1,M]
                                arr_rolling_avg_index.transpose((1,0)).reshape((DD+1,1,MM))[-1-days_before_final_pred_day-1])
                        if row.value == 'sector':   # as above but average over "ticker" dimension
                            for sector in self.sector_lists_dict.keys():
                                tickers_in_sector = self.sector_lists_dict[sector]
                                indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                                warnings.filterwarnings(action='ignore', message='Mean of empty slice')
                                arr_sector = np.nanmean(                                                    #!!!!
                                    arr_rolling_avg[:, indices_of_tickers_in_sector, :], axis=1).transpose((1,0))    #[D-20, M]
                                warnings.filterwarnings(action='default', message='Mean of empty slice')
                                if col.value == 'mae'  :
                                    assert np.isnan(arr_sector[-1-days_before_final_pred_day]).all()
                                for t in indices_of_tickers_in_sector:
                                    # arr_X_5D[:,t,:,row_num,col_num] = arr_sector
                                    arr_X_5D[-1-days_before_final_pred_day,t,:,row_num,col_num] = arr_sector[-1-days_before_final_pred_day-1]
                        if row_num> 2:
                            extended_lists_dict = extended_rows_dict[row.value]
                            for sector in extended_lists_dict.keys(): #sector now in air quotes
                                tickers_in_sector = extended_lists_dict[sector]
                                indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                                warnings.filterwarnings(action='ignore', message='Mean of empty slice')
                                arr_sector = np.nanmean(                                                    #!!!!
                                    arr_rolling_avg[:, indices_of_tickers_in_sector, :], axis=1).transpose((1,0))    #[D-20, M]
                                warnings.filterwarnings(action='default', message='Mean of empty slice')
                                if col.value == 'mae'  :
                                    assert np.isnan(arr_sector[-1-days_before_final_pred_day]).all()
                                for t in indices_of_tickers_in_sector:
                                    # arr_X_5D[:,t,:,row_num,col_num] = arr_sector
                                    arr_X_5D[-1-days_before_final_pred_day,t,:,row_num,col_num] = arr_sector[-1-days_before_final_pred_day-1]
        self.xy_preds = xy_preds
        return (arr_X_5D.reshape(-1, MM, NUM_SCOPE, NUM_MEASURE), 
                xy_preds[target_list].values.reshape((-1,TT,1))[DAYS_BACK:,:,:].reshape((-1,1)), 
                max_y_limit_for_final_model)

    def load_stock_hist(self,output_name=None,fdo=None,forward_padding=20, cut_off_date = None):
        output_name = self.output_name
        if fdo:
            shortlist_tl = fdo.TickerList.loc[(fdo.TickerList.Ticker.isin(list(self.ticker_to_sector_df.index)) )]
            all_tris, gaps = fdo.get_cleaned_mktcaptri_indiv(shortlist_tl, 9999)
            if cut_off_date:
                all_tris = all_tris.loc[(all_tris.index<=cut_off_date)].copy()

            group_tri_dict = {}             # empty dict to receive all dataframes of tris of groups
            group_mktcap_dict = {}          # empty dict to receive latest non-zero mkt cap of each group (single number each)
            for sector in self.sector_lists_dict.keys():
                tickers_in_sector = self.sector_lists_dict[sector]
                group_name_out = "*"+sector
                # indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                pd_group_tri, group_mktcap = fdo.calc_group_tri_faster(tickers_in_sector, mktcap_df=all_tris)  #pass in list of components, get back the tri as dataframe plus final mkt cap value
                # collect these in the group_tri_dict
                group_tri_dict[group_name_out] = pd_group_tri
                group_mktcap_dict[group_name_out] = group_mktcap
            dfbydate_mktcaptri_groups = pd.concat(list(group_tri_dict.values()),axis=1)
            dfbydate_mktcaptri_groups.columns=group_tri_dict.keys()
            dfbydate_mktcaptri_groups = dfbydate_mktcaptri_groups.sort_index()
            # else:
            #     dfbydate_mktcaptri_groups, group_mktcap_dict, df_fin_rat  = fdo.create_mktcaptri_groups(shortlist_tl, "Sector",prefix="*")
            
            latest = dfbydate_mktcaptri_groups.ffill().iloc[-1].to_dict()
            for k,v in group_mktcap_dict.items():
                dfbydate_mktcaptri_groups[k] = dfbydate_mktcaptri_groups[k] * v / latest[k]
            all_tris[dfbydate_mktcaptri_groups.columns] = dfbydate_mktcaptri_groups

            # if cut_off_date:
            gp_tris, dict_caps = fdo.calc_group_tri_faster(shortlist_tl.Ticker, mktcap_df=all_tris)
            # else:
            #     gp_tris, dict_caps = fdo.calc_group_tri_faster(shortlist_tl.Ticker)
            gp_tris.columns = ['all']
            latest = gp_tris['all'].ffill().iloc[-1]
            gp_tris['all'] = gp_tris['all'] * dict_caps / latest
            all_tris['all'] = gp_tris['all']
            self.all_tris_df = all_tris

            shares_in_issue_dict = fdo.TickerList.set_index("Ticker")['shares_in_issue'].to_dict()
            volume_list = []
            for ticker in list(self.ticker_to_sector_df.index):
                zzz = pd.DataFrame(fdo.raw_data_dict[ticker]['volume']).rename(columns={"volume":ticker})
                volume_list.append(zzz/shares_in_issue_dict[ticker])
            self.vol_df = pd.concat(list(volume_list),axis=1).sort_index()  #.fillna(method='ffill', axis=0)

        else:
            self.all_tris_df = pd.read_parquet(f"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}.parquet")
            self.vol_df = pd.read_parquet(f"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}_vol.parquet")

        # simple mktcap calculation for groups!
        group_mktcap_dict={}
        for sector in self.sector_lists_dict.keys():
            tickers_in_sector = self.sector_lists_dict[sector]
            # print(sector, tickers_in_sector)
            group_name_out = "*"+sector
            group_mktcap_dict[group_name_out] = self.all_tris_df[self.sector_lists_dict[sector]].sum(axis=1)
        dfbydate_mktcap_groups = pd.concat(list(group_mktcap_dict.values()),axis=1)
        dfbydate_mktcap_groups.columns=group_mktcap_dict.keys()
        dfbydate_mktcap_groups['all'] = dfbydate_mktcap_groups.sum(axis=1)
        dfbydate_mktcap_groups = dfbydate_mktcap_groups.sort_index()
        self.dfbydate_mktcap_groups = dfbydate_mktcap_groups
        self.ln_tris_groups_arr = self.dfbydate_mktcap_groups.ffill(axis=0).transform(np.log).astype('float64').values


        # self.ln_tris_df = self.all_tris_df.transform(np.log).astype('float32')
        # self.ln_tris_arr = self.ln_tris_df.values
        # self.ln_tris_arr = self.all_tris_df.transform(np.log).astype('float64').values
        self.ln_tris_arr = self.all_tris_df.ffill(axis=0).transform(np.log).astype('float64').values
        # self.cuml_ln_tris_arr = np.nancumsum(self.ln_tris_arr,axis=0)
        self.cuml_ln_tris_arr = np.r_[
            np.nancumsum(self.ln_tris_arr,axis=0),
            self.ln_tris_arr[:forward_padding]+np.nan,
            ]
        print(self.ln_tris_arr.shape)
        self.arr_diffs_params=None
        self.rolling_n = None

        self.diff_ln_tris_arr = self.ln_tris_arr[1:] - self.ln_tris_arr[:-1]  #row 0 missing
        self.diff_ln_tris_arr = np.r_[self.diff_ln_tris_arr[0:1]*0,self.diff_ln_tris_arr] # row of zeroes inserted

        self.relI_diff_ln_tris_arr = self.diff_ln_tris_arr - self.diff_ln_tris_arr[:,self.ticker_index_dict['all']][:,None]
        self.relS_diff_ln_tris_arr = self.diff_ln_tris_arr.copy()
        for k,v in self.sector_lists_dict.items():
            n_sector = self.ticker_index_dict[f'*{k}']
            n_ticker_list = [self.ticker_index_dict[x] for x in v]
            self.relS_diff_ln_tris_arr[:,n_ticker_list] -= self.relS_diff_ln_tris_arr[:,n_sector][:,None]

        def get_cuml_up_downs(diffs_arr):
            up_downs_arr = (diffs_arr>0) * 1 - (diffs_arr<0) * 1
            return np.nancumsum(up_downs_arr, axis=0)
        self.cuml_up_downs_arr = get_cuml_up_downs(self.diff_ln_tris_arr)
        self.relI_cuml_up_downs_arr = get_cuml_up_downs(self.relI_diff_ln_tris_arr)
        self.relS_cuml_up_downs_arr = get_cuml_up_downs(self.relS_diff_ln_tris_arr)

        qq = (list(self.all_tris_df.columns))
        self.first_aggregate = np.argmax(np.array(["*" in x for x in qq]))
        qq_tick_only = qq[:self.first_aggregate]
        df_vol_matching = pd.DataFrame(index=self.all_tris_df.index)
        df_vol_matching = df_vol_matching.merge(self.vol_df[qq_tick_only],left_index=True, right_index=True,how="left")
        self.df_vol_matching = df_vol_matching
        self.cuml_vol_arr = df_vol_matching.fillna(0).cumsum(axis=0).astype('float64').values

        self.abs_diff_ln_tris_arr = np.abs(self.diff_ln_tris_arr)
        self.cuml_abs_diff_ln_tris_arr = np.nancumsum(self.abs_diff_ln_tris_arr,axis=0)
        self.cuml_diff_ln_tris_arr = self.ln_tris_arr  #duplicate pointer not a copy

        if not cut_off_date or "all_dates_df" not in self.__dict__.keys():
            dates_list = list(self.all_tris_df.index)
            self.all_dates_df = pd.DataFrame(dates_list,columns=['trading_day']).reset_index(drop=False)
        print(self.all_dates_df.tail())
        return

    def set_combiner(self, stage2_model_type, combiner_param_overrides=None):
        ROOT_PATH = fr'C:\PythonProjects\VSC\Investments\output\{self.output_name}\models'
        with open(fr"{ROOT_PATH}\{stage2_model_type}\combiner_spec.yml", 'r') as f:
            combiner_params_dict = yaml.safe_load(f)
        combiner_params = combiner_params_dict[stage2_model_type]               # combiner params from yaml
        if combiner_param_overrides:
            for k,v in combiner_param_overrides.items():
                combiner_params[k] = v
        stage1_model_type = combiner_params['stage1_model_type']                  
        with open(fr"{ROOT_PATH}\{stage1_model_type}\model_spec.yml", 'r') as f:
            model_params_dict = yaml.safe_load(f)
        s1model_params = model_params_dict[stage1_model_type]                   # stage1 model params from stage1 yaml
        redo_v1 = "stage_1_len_in_days" not in s1model_params.keys()

        if not redo_v1:
            stage1_training_length = s1model_params['stage_1_len_in_days']  
        stage1_look_forward = s1model_params['y_days']
        stage2_training_length = combiner_params['stage_2_len_in_days']
        stage2_lookback = combiner_params['days_back']
        stage2_look_forward = combiner_params['stage2_y_days']
        all_dates_df = self.all_dates_df
        if redo_v1:
            all_dates_df['yymm'] = (pd.to_datetime(all_dates_df['trading_day']).dt.year-2000)*100+pd.to_datetime(all_dates_df['trading_day']).dt.month
            all_dates_df['yymm_dec'] = (pd.to_datetime(all_dates_df['trading_day']).dt.year-2000)*12+pd.to_datetime(all_dates_df['trading_day']).dt.month
            all_dates_df['qtr_dec'] = (all_dates_df['yymm_dec'] + 47) // 3
            all_dates_df['stage1_training_block'] = all_dates_df['qtr_dec']  # was all_dates_df['index'] // stage1_training_length
            all_dates_df['stage2_training_block'] = (all_dates_df['index']-1005-1511) // stage2_training_length  # was +1
        else:
            all_dates_df['stage1_training_block'] = all_dates_df['index'] // stage1_training_length
            all_dates_df['stage2_training_block'] = 1+(all_dates_df['index']-stage1_look_forward) // stage2_training_length

        s1_last_training_date_df = all_dates_df.groupby("stage1_training_block")['index'].max().reset_index()
        s2_first_training_date_dict = all_dates_df.groupby("stage2_training_block")['index'].min().reset_index(
            ).set_index("stage2_training_block")['index'].to_dict()
        zz = s1_last_training_date_df
        s2_model_num_to_latest_s1_model_dict = {
            s2_model_num: zz.loc[(zz['index']<=s2t_first_day-stage2_lookback-stage1_look_forward),"stage1_training_block"].max()
            for s2_model_num,s2t_first_day in s2_first_training_date_dict.items()}
        if "stage1_step_size" in combiner_params.keys():
            stage1_step_size = combiner_params["stage1_step_size"]
            stage1_step_shift = 0
            if "stage1_step_shift" in combiner_params.keys(): stage1_step_shift = combiner_params["stage1_step_shift"]
            s2_model_num_to_latest_s1_model_dict = {
                s2_model_num: ((zz.loc[(zz['index']<=s2t_first_day-stage2_lookback-stage1_look_forward),"stage1_training_block"].max()
                            - stage1_step_shift) // stage1_step_size) * stage1_step_size + stage1_step_shift
                for s2_model_num,s2t_first_day in s2_first_training_date_dict.items()}

        # all_dates_df['stage1_latest_valid_model_for_stage2_training'] = all_dates_df['stage2_training_block'].map(s2_model_num_to_latest_s1_model_dict)
        all_dates_df['stage2_latest_valid_model'] = all_dates_df['stage2_training_block'].shift(periods=stage2_look_forward+stage2_training_length-1)
        all_dates_df['stage1_latest_valid_model'] = all_dates_df['stage2_latest_valid_model'].map(s2_model_num_to_latest_s1_model_dict)

        self.s2_model_num_to_latest_s1_model_dict = s2_model_num_to_latest_s1_model_dict

        # all_dates_df['stage1_latest_valid_model_for_stage2_training'] = all_dates_df['stage1_training_block'].shift(
        #                                                 periods=stage1_look_forward+stage1_training_length+stage2_lookback)
        # all_dates_df['stage2_latest_valid_model'] = all_dates_df['stage2_training_block'].shift(periods=stage2_look_forward+stage2_training_length)
        # zdict = all_dates_df.groupby("stage2_training_block")['stage1_latest_valid_model_for_stage2_training'].min().to_dict()
        # all_dates_df['stage1_latest_valid_model'] = all_dates_df['stage2_latest_valid_model'].map(zdict)

        self.stage2_model_type = stage2_model_type
        self.combiner_params = combiner_params
        self.stage1_model_type = stage1_model_type
        self.s1model_params = s1model_params
        self.combiner_fields_df = pd.read_csv(fr"{ROOT_PATH}\{stage2_model_type}\combiner_fields.csv")

        return
    
    def get_pred_requirements(self, earliest_stage2_pred_date,cut_off_date=None):
        '''
        given date, return:
        a) list of dates from that point onwards 
        b) list of dates needed if we need to train s1 models
        c) list of dates needed if we need to train s2 models, but not s1
        '''
        all_dates_df = self.all_dates_df
        if cut_off_date:
            all_dates_df = all_dates_df.loc[(all_dates_df.trading_day<=cut_off_date)].copy()
        self.saved_RM = len(all_dates_df.trading_day)

        pred_dates_df = all_dates_df.loc[(all_dates_df.trading_day>=earliest_stage2_pred_date)]
        sim_dates = pred_dates_df.trading_day.to_list()
        s1_models_list = [int(x) for x in pred_dates_df.stage1_latest_valid_model.unique()]
        s2_models_list = [int(x) for x in pred_dates_df.stage2_latest_valid_model.unique()]
        num_models_at_a_time = self.combiner_params['num_models_at_a_time']
        # s1_models_prefix = [s1_models_list[0]-num_models_at_a_time +x +1 for x in range(num_models_at_a_time-1)]

        s1_models_list_expanded = [x+1 for x in range(s1_models_list[0]-num_models_at_a_time,s1_models_list[-1])]

        return sim_dates, s1_models_list_expanded, s2_models_list

        # if stage1 training is reqd...
        todays_date_index = all_dates_df.loc[(all_dates_df.trading_day>=earliest_stage2_pred_date)].index.min()
        all_dates_df_row = all_dates_df.loc[todays_date_index]
        stage1_latest_valid_model = all_dates_df_row['stage1_latest_valid_model']
        stage2_latest_valid_model = all_dates_df_row['stage2_latest_valid_model']
        stage2_look_forward = self.combiner_params['stage2_y_days']
        num_models_at_a_time = self.combiner_params['num_models_at_a_time']
        stage1_model_nums = [int(stage1_latest_valid_model)-x for x in range(num_models_at_a_time)]
        earliest_training_block_start_index = all_dates_df.loc[
                                                (all_dates_df.stage1_training_block==stage1_model_nums[-1])].index.min()
        earliest_training_data_start_index = earliest_training_block_start_index - self.history_reqd_days
        assert earliest_training_data_start_index >= 0
        xydf_dates_list_full = list(all_dates_df.trading_day)
        xydf_dates_list_used_for_s1_training = xydf_dates_list_full[earliest_training_block_start_index:]

        earliest_s2_training_block_start_index = all_dates_df.loc[
                                                (all_dates_df.stage2_training_block==stage2_latest_valid_model)].index.min()
        xydf_dates_list_used_for_s2_training = xydf_dates_list_full[earliest_s2_training_block_start_index:]


        return sim_dates

    def get_rm_RM_for_xydf_build(self, sim_dates, s1_models_to_fit, s2_models_to_fit, days_for_pred_ranking=1):
        first_sim_date_index = self.all_dates_df.loc[(self.all_dates_df.trading_day>=sim_dates[0])].index.min()

        DAYS_BACK = self.combiner_params['days_back']
        first_xydf_date_index = first_sim_date_index-days_for_pred_ranking+1-DAYS_BACK

        if len(s2_models_to_fit)>0:   # need training data for earliest model onwards
            earliest_s2_model_to_train = s2_models_to_fit[0]
            earliest_s2_training_block_start_index = self.all_dates_df.loc[
                                      (self.all_dates_df.stage2_training_block==earliest_s2_model_to_train)].index.min()
            DAYS_BACK = self.combiner_params['days_back']
            STAGE_2_LEN_IN_DAYS = self.combiner_params['stage_2_len_in_days']
            earliest_xydf_date_index_for_s2_training = earliest_s2_training_block_start_index+1-STAGE_2_LEN_IN_DAYS-DAYS_BACK
            if earliest_xydf_date_index_for_s2_training < first_xydf_date_index: 
                first_xydf_date_index = earliest_xydf_date_index_for_s2_training

        if len(s1_models_to_fit)>0:   # need training data for earliest model onwards
            earliest_s1_model_to_train = s1_models_to_fit[0]
            earliest_s1_training_block_start_index = self.all_dates_df.loc[
                                      (self.all_dates_df.stage1_training_block==earliest_s1_model_to_train)].index.min()
            if earliest_s1_training_block_start_index < first_xydf_date_index: 
                first_xydf_date_index = earliest_s1_training_block_start_index
        return first_xydf_date_index, self.saved_RM #len(self.all_dates_df.trading_day)

    def build_xydf(self, dates_list, x_col_specs_df=None, y_col_specs_df=None):
        if not x_col_specs_df : x_col_specs_df=self.x_col_specs_df
        if not y_col_specs_df : y_col_specs_df=self.y_col_specs_df
        zz = self.get_all_x_layers(dates_list, x_col_specs_df)    #creates stacked_index
        xxdf = pd.DataFrame(zz,index=pd.MultiIndex.from_tuples(self.stacked_index),columns=x_col_specs_df.name.to_list())

        yy = self.get_all_y_layers(dates_list, y_col_specs_df)
        yydf = pd.DataFrame(yy,index=pd.MultiIndex.from_tuples(self.stacked_index),columns=y_col_specs_df.name.to_list())
        self.xydf = pd.concat([xxdf,yydf],axis=1).reset_index(drop=False).rename(columns={"level_0":"ticker","level_1":"date",})
        self.xydf['trading_day'] = pd.to_datetime(self.xydf['date']).dt.date
        self.xydf_mask = ~self.xydf.isnull().any(axis=1)
        return


    def get_all_y_layers(self, data_rows, col_specs_df):
        self.y_col_specs_df = col_specs_df.copy()
        Nrf = len(self.y_col_specs_df)
        rm,RM = data_rows

        qq = (list(self.all_tris_df.columns))
        Ndt_date_list = list(self.all_tris_df.index)[rm:RM] 
        Ndt = len(Ndt_date_list)

        stacked_index = [(a,b) for b in Ndt_date_list for a in qq[:self.first_aggregate] ]
        self.stacked_index = stacked_index
        arr_y_long = np.zeros((len(stacked_index),Nrf), dtype='float32')
        arr_y_long[:] = np.nan
        for spec_row_num,_ in enumerate(list(self.y_col_specs_df.index)):
            xl = self.get_y_layer(data_rows, spec_row_num)
            arr_y_long[:,spec_row_num] = xl[:,:self.first_aggregate].flatten()
        return arr_y_long

    def get_y_layer(self, data_rows, spec_row_num):
        spec_row = self.y_col_specs_df.iloc[spec_row_num]
        assert spec_row['type'] == 'y'
        rm,RM = data_rows
        to_start, to_end = spec_row.to_start, spec_row.to_end

        from_arr = self.ln_tris_arr[rm:RM]
        to_arr = (self.cuml_ln_tris_arr[rm+to_end  :RM+to_end  ]-
                  self.cuml_ln_tris_arr[rm+to_start:RM+to_start]) / (to_end-to_start)
        return to_arr - from_arr

    def get_all_x_layers(self, data_rows, col_specs_df):
        self.x_col_specs_df = col_specs_df.copy()
        Nrf = len(self.x_col_specs_df)
        rm,RM = data_rows

        qq = (list(self.all_tris_df.columns))
        Ndt_date_list = list(self.all_tris_df.index)[rm:RM] 
        Ndt = len(Ndt_date_list)
        self.Ndt_day = pd.Series([pd.to_datetime(x) for x in Ndt_date_list]).dt.day_of_week.values
        Ndt_date_list_prev_day = list(self.all_tris_df.index)[rm-1:RM-1] 
        self.Ndt_time_elapsed = pd.Series([(pd.to_datetime(today)-pd.to_datetime(prev)).days 
                                           for today,prev in zip(Ndt_date_list,Ndt_date_list_prev_day)]).values

        stacked_index = [(a,b) for b in Ndt_date_list for a in qq[:self.first_aggregate] ]
        self.stacked_index = stacked_index
        arr_x_long = np.zeros((len(stacked_index),Nrf), dtype='float32')
        arr_x_long[:] = np.nan
        for spec_row_num,_ in enumerate(list(self.x_col_specs_df.index)):
            xl = self.get_x_layer(data_rows, spec_row_num)
            arr_x_long[:,spec_row_num] = xl[:,:self.first_aggregate].flatten()
        return arr_x_long
    
    def get_x_layer(self, data_rows, spec_row_num):
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        rm,RM = data_rows 
        if spec_row['type'] == 'sp':
            x_layer = self.get_sp_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'dev':
            x_layer = self.get_dev_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'UD':
            x_layer = self.get_UD_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'mktcap':
            x_layer = self.get_mktcap_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'ohe':
            x_layer = self.get_ohe_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'vol':
            x_layer = self.get_vol_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'day':
            x_layer = self.ln_tris_arr[rm:RM]*0+self.Ndt_day.reshape(-1,1)
        if spec_row['type'] == 'time_elapsed':
            x_layer = self.ln_tris_arr[rm:RM]*0+self.Ndt_time_elapsed.reshape(-1,1)
        if spec_row['type'] == 'exp':
            x_layer = self.get_exp_layer(data_rows,spec_row_num)
        if spec_row['type'] == 'rho':
            x_layer = self.get_rho_layer(data_rows,spec_row_num)
        if spec_row['type'] in ['absdiff','dir','LTdir','samesign',]:
            x_layer = self.get_dir_layer(data_rows,spec_row_num)
        return x_layer

    def get_rho_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows 
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        rolling_nnn = int(spec_row['n'])        
        self.rolling_nnn_min_ln_tris_arr = self.ln_tris_arr*0
        self.rolling_nnn_max_ln_tris_arr = self.ln_tris_arr*0
        for row_num in range(rm,RM):  #self.ln_tris_arr.shape[0]):
            self.rolling_nnn_min_ln_tris_arr[row_num]= (np.min(self.ln_tris_arr[:row_num+1][-rolling_nnn:],axis=0))
            self.rolling_nnn_max_ln_tris_arr[row_num]= (np.max(self.ln_tris_arr[:row_num+1][-rolling_nnn:],axis=0))
        self.rho_rolling_nnn_arr = ((self.ln_tris_arr                -self.rolling_nnn_min_ln_tris_arr)
                                    /
                             np.maximum((self.rolling_nnn_max_ln_tris_arr-self.rolling_nnn_min_ln_tris_arr),1E-9))
        return self.rho_rolling_nnn_arr[rm:RM]

    def get_dir_layer(self, data_rows, spec_row_num):
        def roll_n(array_in, n):
            return np.r_[
                         array_in[0:n]*0,
                         array_in[n:] - array_in[:-n]
                         ]
        rm,RM = data_rows #adjust for missing row!!!
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        rolling_n = int(spec_row['n'])
        over_k = spec_row['k']
        rolling_m = int(spec_row['m'])
        if self.rolling_n != rolling_n:
            self.rolling_n = rolling_n
            self.rolling_n_diff_ln_tris_arr=roll_n(self.cuml_diff_ln_tris_arr,self.rolling_n)
            self.rolling_n_abs_diff_ln_tris_arr=roll_n(self.cuml_abs_diff_ln_tris_arr,self.rolling_n)+1E-9
            self.rolling_n_directedness=self.rolling_n_diff_ln_tris_arr/self.rolling_n_abs_diff_ln_tris_arr

        if spec_row['type'] == 'absdiff':   #in ['absdiff','dir','LTdir','samesign',]:
            return self.rolling_n_abs_diff_ln_tris_arr[rm:RM]
        if spec_row['type'] == 'dir':   #in ['absdiff','dir','LTdir','samesign',]:
            return self.rolling_n_directedness[rm:RM]
        if spec_row['type'] == 'LTdir':   #in ['absdiff','dir','LTdir','samesign',]:
            self.over_k = over_k
            self.overk_abs_rolling_n_directedness = (np.abs(self.rolling_n_directedness)>self.over_k)*1
            self.cuml_overk_abs_rolling_n_directedness = np.nancumsum(self.overk_abs_rolling_n_directedness,axis=0)

            self.rolling_m = rolling_m
            self.avg_rolling_m_overk_abs_rolling_n_directedness=roll_n(
                self.cuml_overk_abs_rolling_n_directedness,self.rolling_m) / self.rolling_m
            return self.avg_rolling_m_overk_abs_rolling_n_directedness[rm:RM]
        if spec_row['type'] == 'samesign':
            self.numdays_samesign_rolling_n_diff_ln_tris_arr = self.rolling_n_diff_ln_tris_arr*0
            for row_num in list(range(self.rolling_n_diff_ln_tris_arr.shape[0]))[1:]:
                self.numdays_samesign_rolling_n_diff_ln_tris_arr[row_num] = np.where(
                    self.rolling_n_diff_ln_tris_arr[row_num]*self.rolling_n_diff_ln_tris_arr[row_num-1]>0,
                    self.numdays_samesign_rolling_n_diff_ln_tris_arr[row_num-1]+1,0
                )
            self.over_kk = over_k
            self.overkk_numdays_samesign_rolling_n_diff_ln_tris_arr = ((self.numdays_samesign_rolling_n_diff_ln_tris_arr)>self.over_kk)*1
            self.cuml_overkk_numdays_samesign_rolling_n_diff_ln_tris_arr = np.nancumsum(self.overkk_numdays_samesign_rolling_n_diff_ln_tris_arr,axis=0)

            self.rolling_mm = rolling_m
            self.avg_rolling_mm_cuml_overkk_numdays_samesign_rolling_n_diff_ln_tris_arr=roll_n(
                self.cuml_overkk_numdays_samesign_rolling_n_diff_ln_tris_arr,self.rolling_mm) / self.rolling_mm
            return self.avg_rolling_mm_cuml_overkk_numdays_samesign_rolling_n_diff_ln_tris_arr[rm:RM]
        print("should not be here - dir_layer")
        return

    def get_exp_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows #adjust for missing row!!!
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        gamma = spec_row['k']
        filler = 0.000_4
        self.exp_rolling_ln_tris_arr = np.nan_to_num(self.ln_tris_arr)*0+filler
        for row_num in list(range(self.ln_tris_arr.shape[0]))[1:]:
            self.exp_rolling_ln_tris_arr[row_num] = (self.exp_rolling_ln_tris_arr[row_num-1]*gamma 
                                                     + np.nan_to_num(self.ln_tris_arr[row_num],filler)*(1-gamma))
        return self.exp_rolling_ln_tris_arr[rm:RM]

    def get_vol_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows #no missing row!!!
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        from_start = spec_row['from_start']
        to_start = spec_row['to_start']
        return (self.cuml_vol_arr[rm-to_start  -1:RM-to_start  -1]-
                self.cuml_vol_arr[rm-from_start-1:RM-from_start-1]) / (from_start-to_start)

    def get_ohe_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        one_hot = self.ln_tris_arr[rm:RM] * 0
        sector = spec_row['source']
        n_ticker_list = [self.ticker_index_dict[x] for x in self.sector_lists_dict[sector]]
        one_hot[:,n_ticker_list] = 1
        return one_hot

    def get_mktcap_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        source_arr = self.ln_tris_arr[rm:RM]

        if self.use_mktcap_arrs:
            if spec_row['source'] == 'relI':
                return source_arr * 0 + self.mktcal_relI_arr
            if spec_row['source'] == 'relS':
                return source_arr * 0 + self.mktcal_relS_arr

        if self.use_simple_mktcap_arrs:
            group_source_arr = self.ln_tris_groups_arr[rm:RM]
            # xl[:,:self.first_aggregate].
            if spec_row['source'] == 'relI':
                return source_arr - group_source_arr[:,self.ticker_index_dict['all']-self.first_aggregate][:,None]
            source_arr = self.ln_tris_arr[rm:RM].copy()
            if spec_row['source'] == 'relS':
                for k,v in self.sector_lists_dict.items():
                    n_sector = self.ticker_index_dict[f'*{k}']-self.first_aggregate
                    n_ticker_list = [self.ticker_index_dict[x] for x in v]
                    source_arr[:,n_ticker_list] = source_arr[:,n_ticker_list] - group_source_arr[:,n_sector][:,None]
                return source_arr
            print('WTF')

        if spec_row['source'] == 'relI':
            return source_arr - source_arr[:,self.ticker_index_dict['all']][:,None]
        source_arr = self.ln_tris_arr[rm:RM].copy()
        if spec_row['source'] == 'relS':
            for k,v in self.sector_lists_dict.items():
                n_sector = self.ticker_index_dict[f'*{k}']
                n_ticker_list = [self.ticker_index_dict[x] for x in v]
                source_arr[:,n_ticker_list] -= source_arr[:,n_sector][:,None]
            return source_arr
        print('WTF')
        return

    def get_UD_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows #adjust for missing row!!! except there isn't one
        # rm,RM = rm-1,RM-1
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        from_start = spec_row['from_start']
        to_start = 0
        if pd.isna(spec_row['source']): 
            return (self.cuml_up_downs_arr[rm-to_start  :RM-to_start]-
                    self.cuml_up_downs_arr[rm-from_start:RM-from_start]) / (from_start-to_start)
        if spec_row['source'] == 'relI':
            return (self.relI_cuml_up_downs_arr[rm-to_start  :RM-to_start]-
                    self.relI_cuml_up_downs_arr[rm-from_start:RM-from_start]) / (from_start-to_start)
        if spec_row['source'] == 'relS':
            return (self.relS_cuml_up_downs_arr[rm-to_start  :RM-to_start]-
                    self.relS_cuml_up_downs_arr[rm-from_start:RM-from_start]) / (from_start-to_start)

        arr_avgs = (self.cuml_up_downs_arr[rm-to_start  :RM-to_start]-
                    self.cuml_up_downs_arr[rm-from_start:RM-from_start]) / (from_start-to_start)
        if spec_row['source'] == 'I':
            return arr_avgs - arr_avgs[:,self.ticker_index_dict['all']][:,None]
        if spec_row['source'] == 'S':
            for k,v in self.sector_lists_dict.items():
                n_sector = self.ticker_index_dict[f'*{k}']
                n_ticker_list = [self.ticker_index_dict[x] for x in v]
                arr_avgs[:,n_ticker_list] -= arr_avgs[:,n_sector][:,None]
            return arr_avgs
        print('WTF')
        return

    def get_dev_layer(self, data_rows, spec_row_num):
        def var_from_line(ln_prices_arr, row_idx, n):
            A = ln_prices_arr[row_idx-n:row_idx]
            B = (np.array(range(n))/n).reshape((-1,1))
            C1 = (ln_prices_arr[row_idx] - ln_prices_arr[row_idx-n]).reshape((1,-1))
            C = C1 * B
            lin_prices = C + ln_prices_arr[row_idx-n]
            diffs = lin_prices - A
            D = diffs[1:]
            return (D * D).mean(axis=0)

        rm,RM = data_rows
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        arr_var = self.ln_tris_arr + np.nan
        for row_idx in range(rm,RM):
            arr_var[row_idx] = var_from_line(self.ln_tris_arr, row_idx, spec_row['from_start'])
        return arr_var[rm:RM]


    def get_sp_layer(self, data_rows, spec_row_num):
        rm,RM = data_rows
        spec_row = self.x_col_specs_df.iloc[spec_row_num]
        arr_diffs_params_reqd = spec_row["from_start":"to_end"].to_list()
        if arr_diffs_params_reqd != self.arr_diffs_params: # need to re-create arr_diffs
            self.arr_diffs_params = arr_diffs_params_reqd
            from_start, from_end, to_start, to_end = arr_diffs_params_reqd
            if from_end==-1: #point in time
                from_arr = self.ln_tris_arr[rm-from_start:RM-from_start]
            else:
                from_arr = (self.cuml_ln_tris_arr[rm-from_end  -1:RM-from_end  -1]-
                            self.cuml_ln_tris_arr[rm-from_start-1:RM-from_start-1]) / (from_start-from_end)
            if to_end==-1: #point in time
                to_arr = self.ln_tris_arr[rm-to_start:RM-to_start]
            else:
                to_arr = (self.cuml_ln_tris_arr[rm-to_end  -1:RM-to_end  -1]-
                          self.cuml_ln_tris_arr[rm-to_start-1:RM-to_start-1]) / (to_start-to_end)
            self.arr_diffs = to_arr - from_arr
        if pd.isna(spec_row['source']): 
            return self.arr_diffs
        if spec_row['source'] == 'I':
            return self.arr_diffs - self.arr_diffs[:,self.ticker_index_dict['all']][:,None]
        if spec_row['source'] == 'S':
            # cannibalise array diffs here
            self.arr_diffs_params = None #no longer useable
            for k,v in self.sector_lists_dict.items():
                n_sector = self.ticker_index_dict[f'*{k}']
                n_ticker_list = [self.ticker_index_dict[x] for x in v]
                self.arr_diffs[:,n_ticker_list] -= self.arr_diffs[:,n_sector][:,None]
            return self.arr_diffs
        print('WTF')
        return

    @staticmethod
    def get_uncompiled_combo_model(arr_X, num_features, layer_sizes=[], random_seed=42, drop_out_rate=None, 
                                activation='tanh', loss= 'huber', optimizer=tf.keras.optimizers.SGD(learning_rate=0.02), 
                                metrics=[]):
        '''
        arr_X = arr_X_5D.reshape(-1 (ie D x T), MM, NUM_SCOPE, NUM_MEASURE)
        '''
        # if drop_out_rate: layer = keras.layers.Dropout(rate=drop_out_rate)(layer)
        # for nnn in layer_sizes:
        #     layer = keras.layers.Dense(nnn, activation=activation)(layer)
        #     if drop_out_rate: layer = keras.layers.Dropout(rate=drop_out_rate)(layer)
        num_models_at_a_time = layer_sizes[0]
        num_grid_rows = layer_sizes[1]
        NUM_SCOPE = arr_X.shape[2]
        print(arr_X.shape, layer_sizes)
        assert NUM_SCOPE == num_grid_rows

        keras.utils.set_random_seed(random_seed)
        input_layer = keras.layers.Input(shape=arr_X.shape[1:],name='input')
        layer=input_layer
        layer = keras.layers.Conv2D(filters=num_features, 
                                    kernel_size = (1, NUM_SCOPE),  #NUM_MEASURE is treated as "channel" and is always part of the kernel
                                    strides = (1, 1),
                                    padding= 'valid',
                                    activation=activation
                                    )(layer)
        if num_models_at_a_time == 12:
            feature_layer_1 = keras.layers.Reshape((12,num_features,1))(layer)                #(M=num_models,F=num_features,1)
            layer = keras.layers.MaxPooling2D(pool_size=(3,1),strides=None)(feature_layer_1)  #(M/3,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(4,1),strides=None)(layer)               #(M/3/4,F,1)  
            feature_layer_1_summary_1 = keras.layers.Flatten()(layer)

            layer = keras.layers.AvgPool2D(pool_size=(12,1),strides=None)(feature_layer_1)    #(M/12,F,1)
            feature_layer_1_summary_2 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(12,1),strides=None)(feature_layer_1) #(M/12,F,1)
            feature_layer_1_summary_3 = keras.layers.Flatten()(layer)

            concat_layer = keras.layers.Concatenate(axis=-1)([feature_layer_1_summary_1, 
                                                            feature_layer_1_summary_2, 
                                                            feature_layer_1_summary_3, 
                                                            ])
            # layer = keras.layers.Conv2D(filters=7, 
            #                             kernel_size = (3, 1),
            #                             strides = (1, 1),
            #                             padding= 'valid',
            #                             activation=activation
            #                             )(layer)
            output_layer = keras.layers.Dense(1, activation=activation)(concat_layer)
            model = keras.models.Model(inputs=input_layer, outputs=output_layer)
            return model

        if num_models_at_a_time == 24:
            feature_layer_1 = keras.layers.Reshape((24,num_features,1))(layer)                #(M=num_models,F=num_features,1)

            layer = keras.layers.MaxPooling2D(pool_size=(6,1),strides=None)(feature_layer_1)  #(M/6,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(4,1),strides=None)(layer)               #(M/24,F,1)  
            feature_layer_1_summary_1 = keras.layers.Flatten()(layer)

            layer = keras.layers.AvgPool2D(pool_size=(24,1),strides=None)(feature_layer_1)    #(M/12,F,1)
            feature_layer_1_summary_2 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(24,1),strides=None)(feature_layer_1) #(M/12,F,1)
            feature_layer_1_summary_3 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(3,1),strides=None)(feature_layer_1)  #(M/6,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(8,1),strides=None)(layer)               #(M/24,F,1)  
            feature_layer_1_summary_4 = keras.layers.Flatten()(layer)

            concat_layer = keras.layers.Concatenate(axis=-1)([feature_layer_1_summary_1, 
                                                            feature_layer_1_summary_2, 
                                                            feature_layer_1_summary_3, 
                                                            feature_layer_1_summary_4, 
                                                            ])
            # layer = keras.layers.Conv2D(filters=7, 
            #                             kernel_size = (3, 1),
            #                             strides = (1, 1),
            #                             padding= 'valid',
            #                             activation=activation
            #                             )(layer)
            output_layer = keras.layers.Dense(1, activation=activation)(concat_layer)
            model = keras.models.Model(inputs=input_layer, outputs=output_layer)
            return model

        if num_models_at_a_time == 48:
            feature_layer_1 = keras.layers.Reshape((48,num_features,1))(layer)                #(M=num_models,F=num_features,1)

            layer = keras.layers.MaxPooling2D(pool_size=(8,1),strides=None)(feature_layer_1)  #(M/6,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(6,1),strides=None)(layer)               #(M/24,F,1)  
            feature_layer_1_summary_1 = keras.layers.Flatten()(layer)

            layer = keras.layers.AvgPool2D(pool_size=(48,1),strides=None)(feature_layer_1)    #(M/12,F,1)
            feature_layer_1_summary_2 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(48,1),strides=None)(feature_layer_1) #(M/12,F,1)
            feature_layer_1_summary_3 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(3,1),strides=None)(feature_layer_1)  #(M/6,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(16,1),strides=None)(layer)               #(M/24,F,1)  
            feature_layer_1_summary_4 = keras.layers.Flatten()(layer)

            layer = keras.layers.MaxPooling2D(pool_size=(12,1),strides=None)(feature_layer_1)  #(M/6,  F,1)
            layer = keras.layers.AvgPool2D(pool_size=(4,1),strides=None)(layer)               #(M/24,F,1)  
            feature_layer_1_summary_5 = keras.layers.Flatten()(layer)

            concat_layer = keras.layers.Concatenate(axis=-1)([feature_layer_1_summary_1, 
                                                            feature_layer_1_summary_2, 
                                                            feature_layer_1_summary_3, 
                                                            feature_layer_1_summary_4, 
                                                            feature_layer_1_summary_5, 
                                                            ])
            # layer = keras.layers.Conv2D(filters=7, 
            #                             kernel_size = (3, 1),
            #                             strides = (1, 1),
            #                             padding= 'valid',
            #                             activation=activation
            #                             )(layer)
            output_layer = keras.layers.Dense(1, activation=activation)(concat_layer)
            model = keras.models.Model(inputs=input_layer, outputs=output_layer)
            return model
