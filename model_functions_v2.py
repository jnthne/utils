import pandas as pd
import numpy as np
from random import sample
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import backend as K

# import sys
# sys.path.append('C:\PythonProjects\VSC\Investments\code')
# import utils.standard_plot_functions as spf
# import utils.momentum_data_functions as mdf
import datetime
import yaml 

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

        self.ticker_to_sector_df = pd.read_parquet(fr"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}_sector_map.parquet")
        self.ticker_to_sector_dict = self.ticker_to_sector_df["Sector"].to_dict()
        self.sector_lists_dict = self.ticker_to_sector_df.reset_index(drop=False).groupby("Sector")['Ticker'].agg(list).to_dict()
        # create dict mapping aggregate col names to index
        self.ticker_index_df = pd.read_parquet(fr"C:/PythonProjects/VSC/Investments/output/{output_name}/processed_data/a_inputs/{output_name}_ticker_index.parquet")
        self.ticker_index_dict = self.ticker_index_df.reset_index().reset_index().set_index('Ticker')['index'].to_dict()
        self.all_tickers_in_order = list(self.ticker_to_sector_df.index)
        # self.ticker_index_dict = {}
        # for idx, name in enumerate(self.all_tris_df.columns):
        #     self.ticker_index_dict[name] = idx

        if load_stock_hist: self.load_stock_hist(output_name,fdo=fdo,forward_padding=forward_padding)
        if load_xydf: self.load_xydf()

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
                        stage1_max_y_limit = None):
        combiner_rows_df=combiner_fields_df.loc[(combiner_fields_df.type=="row")].copy()
        combiner_cols_df=combiner_fields_df.loc[(combiner_fields_df.type=="col")].copy()
        NUM_SCOPE=combiner_rows_df.idx.max()+1
        NUM_MEASURE=combiner_cols_df.idx.max()+1

        dates_for_pred_array = self.all_dates_list[(self.all_dates_list.index(END_DATE)+1-STAGE_2_LEN_IN_DAYS-DAYS_BACK)
                                                :(self.all_dates_list.index(END_DATE)+1)]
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

        xydf = self.xydf
        # param_list_in_scope = param_list_df.loc[(param_list_df.max_y_date<max_y_limit_for_final_model)][:MM].reset_index()
        xy_preds = xydf.loc[(xydf.date.isin(dates_for_pred_array))]
        arr_preds = np.zeros((DD_XTN * TT, MM), 'float16')
        for idx, stage1_model_num in enumerate(stage1_model_nums):       #param_list_in_scope.iterrows():
            reg = model_dict[stage1_model_num]                         #v2 change
            arr_preds[:, idx] = reg.predict(xy_preds[x_cols])
        assert xy_preds.shape[0] == DD_XTN * TT
        assert len(xydf.ticker.unique()) * len(xydf.date.unique()) == len(xydf)

        arr_X_5D = np.zeros((DD, TT, MM, NUM_SCOPE, NUM_MEASURE), 'float16')
        for col_num, col in combiner_cols_df.iterrows():
            col_num = col.idx
            if col.value == 'pred' : current_scores_array = arr_preds                                         # [(D,T) , M]
            if col.value == 'mae'  : current_scores_array = np.abs(arr_preds - xy_preds[target_list].values)  # [(D,T) , M]
            if col.value == 'rtn'  : current_scores_array = (
                            np.where(arr_preds> RTN_THRESHOLD, xy_preds[target_list].values, 0)        
                            +np.where(arr_preds<-RTN_THRESHOLD,-xy_preds[target_list].values, 0))        # [(D,T) , M]
            for row_num, row in combiner_rows_df.iterrows():
                row_num = row.idx
                if row.value == 'stock':
                    if col.value == 'pred' :
                        arr_preds_D_T_M = current_scores_array.reshape((-1,TT,MM))[DAYS_BACK:,:,:]   #.reshape((-1,MM))
                        arr_X_5D[:,:,:,row_num,col_num] = arr_preds_D_T_M
                    else:  # need rolling avg
                        arr_cumsum = current_scores_array.reshape((DD_XTN,-1,MM)).transpose((2,1,0)).cumsum(axis=-1)
                        arr_rolling_avg = (arr_cumsum[:, :, DAYS_BACK:] - arr_cumsum[:, :, :-DAYS_BACK]) / DAYS_BACK  #[M, T, D-20] 
                        arr_X_5D[:,:,:,row_num,col_num] = arr_rolling_avg.transpose((2,1,0)) #.reshape((-1,MM))
                if row.value == 'index':   # as above but average over "ticker" dimension
                    if col.value == 'pred' :
                        arr_X_5D[:,:,:,row_num,col_num] = np.nanmean(arr_preds_D_T_M,axis=1).reshape((DD,1,MM))
                    else:  # already have rolling avgs by ticker - avg down to index level
                        arr_rolling_avg_index = np.nanmean(arr_rolling_avg, axis=1)        #[M, D-20]
                        arr_X_5D[:,:,:,row_num,col_num] = arr_rolling_avg_index.transpose((1,0)).reshape((DD,1,MM))
                if row.value == 'sector':   # as above but average over "ticker" dimension
                    for sector in self.sector_lists_dict.keys():
                        tickers_in_sector = self.sector_lists_dict[sector]
                        indices_of_tickers_in_sector = [self.ticker_index_dict[x] for x in tickers_in_sector]
                        if col.value == 'pred' :
                            arr_sector = np.nanmean(arr_preds_D_T_M[:,indices_of_tickers_in_sector,:],axis=1)   #[D-20,M]
                        else:  # already have rolling avgs by ticker - avg down to index level
                            arr_sector = np.nanmean(
                                arr_rolling_avg[:, indices_of_tickers_in_sector, :], axis=1).transpose((1,0))    #[D-20, M]
                        for t in indices_of_tickers_in_sector:
                            arr_X_5D[:,t,:,row_num,col_num] = arr_sector
        return (arr_X_5D.reshape(-1, MM, NUM_SCOPE, NUM_MEASURE), 
                xy_preds[target_list].values.reshape((-1,TT,1))[DAYS_BACK:,:,:].reshape((-1,1)), 
                max_y_limit_for_final_model)

    def load_stock_hist(self,output_name,fdo=None,forward_padding=20):

        if fdo:
            shortlist_tl = fdo.TickerList.loc[(fdo.TickerList.Ticker.isin(list(self.ticker_to_sector_df.index)) )]
            all_tris, gaps = fdo.get_cleaned_mktcaptri_indiv(shortlist_tl, 9999)
            dfbydate_mktcaptri_groups, group_mktcap_dict, df_fin_rat  = fdo.create_mktcaptri_groups(shortlist_tl, "Sector",prefix="*")
            latest = dfbydate_mktcaptri_groups.ffill().iloc[-1].to_dict()
            for k,v in group_mktcap_dict.items():
                dfbydate_mktcaptri_groups[k] = dfbydate_mktcaptri_groups[k] * v / latest[k]
            all_tris[dfbydate_mktcaptri_groups.columns] = dfbydate_mktcaptri_groups
            gp_tris, dict_caps = fdo.calc_group_tri_faster(shortlist_tl.Ticker)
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


        # self.ln_tris_df = self.all_tris_df.transform(np.log).astype('float32')
        # self.ln_tris_arr = self.ln_tris_df.values
        self.ln_tris_arr = self.all_tris_df.transform(np.log).astype('float64').values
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

        return

    def build_xydf(self, dates_list, x_col_specs_df, y_col_specs_df):
        zz = self.get_all_x_layers(dates_list, x_col_specs_df)    #creates stacked_index
        xxdf = pd.DataFrame(zz,index=pd.MultiIndex.from_tuples(self.stacked_index),columns=x_col_specs_df.name.to_list())

        yy = self.get_all_y_layers(dates_list, y_col_specs_df)
        yydf = pd.DataFrame(yy,index=pd.MultiIndex.from_tuples(self.stacked_index),columns=y_col_specs_df.name.to_list())
        self.xydf = pd.concat([xxdf,yydf],axis=1).reset_index(drop=False).rename(columns={"level_0":"ticker","level_1":"date",})
        self.xydf['trading_day'] = pd.to_datetime(self.xydf['date']).dt.date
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
