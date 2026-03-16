##  Import packages  ## 
####################### 

import pandas as pd
import numpy as np
from random import sample
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K

def nancumsum_length_n(a, n=3):
    ret = np.nancumsum(a, dtype=float, axis=0)
    ret[n:] = ret[n:] - ret[:-n]
    return ret

def rowwise_cos_sim(a,b):
    moda = (a * a).sum(1)
    modb = (b * b).sum(1)
    return (a * b).sum(1)/np.sqrt(moda*modb)

# def cos_sim_3d(a,b):
#     moda = (a * a).sum(-1)                       # a is (D,T)       moda is (D)
#     modb = (b * b).sum(-1)                       # b is (M, D, T)   modb is (M,D)
#                                                  # moda x modb is (M,D)
#     return (a * b).sum(-1)/np.sqrt(moda*modb)

# nan friendly version
def cos_sim_3d(a_in,b_in):
    a_in_na=np.where(np.isnan(a_in),np.nan,1)
    b_in_na=np.where(np.isnan(b_in),np.nan,1)
    a = a_in * b_in_na
    b = b_in * a_in_na
    moda = np.nansum(a * a,axis=-1)                       # a is (D,T)       moda is (D)
    modb = np.nansum(b * b,axis=-1)                       # b is (M, D, T)   modb is (M,D)
    prod = np.nansum(a * b,axis=-1)     
    divisor = np.maximum(1,np.sqrt(moda*modb))
    return prod/divisor      # moda x modb is (M,D)

@tf.function
def tfcos_sim_3d(a,b):
    moda = tf.reduce_sum(a * a)                       # a is (D,T)       moda is (D)
    modb = tf.reduce_sum(b * b)                       # b is (M, D, T)   modb is (M,D)
    prod = tf.reduce_sum(a * b)                                                # moda x modb is (M,D)
    div = tf.sqrt(moda*modb)
    return_val = tf.divide(prod,div)
    return return_val * 100.
import tensorflow_probability as tfp
@tf.function
def top10rtn(y_true,y_pred):
    thresh = tfp.stats.percentile(y_pred, 90, interpolation='linear')
    above = y_pred > thresh
    above_count = tf.reduce_sum(tf.where(above, 1.0, 0.0))
    above_true = tf.reduce_sum(tf.where(above, y_true, 0.0))
    above_rtn = above_true / above_count
    return (above_rtn - tf.reduce_mean(y_true)) * 100.
@tf.function
def top1rtn(y_true,y_pred):
    thresh = tfp.stats.percentile(y_pred, 99, interpolation='linear')
    above = y_pred > thresh
    above_count = tf.reduce_sum(tf.where(above, 1.0, 0.0))
    above_true = tf.reduce_sum(tf.where(above, y_true, 0.0))
    above_rtn = above_true / above_count
    return (above_rtn - tf.reduce_mean(y_true)) * 100.

# output wanted:
# y will be one col, num rows = num_dates x num_stocks (ordered by stock then date)
# x will be same length but one col per kernel used
# will build x column by column
# Question - what is num_dates?
# Suppose have N dates and kernel of length k.  Resulting "valid" convolution is N-k+1.  
# Suppose y is forward diff by 1 day, then lose final day in dataset => num_dates = N-k
# more generally if y is forward diff by fwd days, num_dates = N-k+1-fwd
def get_RSI(
    ln_tris,
    lookback_period_list = [50,100],
    smoothing_period_list = [50,100],
):
    kern_names = []
    delta_ln_tris = ln_tris.diff().iloc[1:]
    num_tickers = delta_ln_tris.shape[1]
    N = delta_ln_tris.shape[0]
    num_dates = N
    dates = list(ln_tris.index[1:]) * num_tickers
    ticks = [[t]*num_dates for t in ln_tris.columns]
    ticks2 = [x for xs in ticks for x in xs]

    # initialise output df
    zdf = pd.DataFrame(np.c_[dates, ticks2],columns=["date","ticker",])
    simple_gains  = (np.where(delta_ln_tris>0,delta_ln_tris,0))
    simple_losses = -(np.where(delta_ln_tris<0,delta_ln_tris,0))
    gains  = (np.where(delta_ln_tris>0,delta_ln_tris,np.nan))
    losses = -(np.where(delta_ln_tris<0,delta_ln_tris,np.nan))
    gain_counts  = (np.where(delta_ln_tris>0,1,np.nan))
    loss_counts = (np.where(delta_ln_tris<0,1,np.nan))
    list_of_kernels2, kern_names = get_list_of_kernels(smoothing_period_list, types=["avg","decay"], prefix="")
    X = np.zeros((num_dates*num_tickers,len(lookback_period_list)*len(list_of_kernels2)*2))  
    col_count = 0
    new_kern_names=[]
    for nn in lookback_period_list:
        # this version misunderstanding of how RSI typically calculated
        # calculates average gains over days with gains
        javerage_gains = nancumsum_length_n(gains, nn) / np.maximum(1., nancumsum_length_n(gain_counts, nn))
        javerage_losses = nancumsum_length_n(losses, nn) / np.maximum(1., nancumsum_length_n(loss_counts, nn))
        RSI_pt1 = javerage_gains/np.maximum(1., (javerage_gains+javerage_losses))-.5
        RSI_pt1 = np.where(np.isnan(RSI_pt1), 0., RSI_pt1)
        zdf[f'jRSI1_{nn}'] = np.reshape(RSI_pt1,-1,order="F")
        apply_kernels(X, RSI_pt1, list_of_kernels2, col_count, num_dates_to_drop_from_tail=0, num_dates_to_output=num_dates,mode='je')
        new_kern_names += [f"jRSI1_{nn}_{k}" for k in kern_names]
        col_count += len(list_of_kernels2)
#        for mm in smoothing_period_list:
        average_gains = nancumsum_length_n(simple_gains, nn) / nn
        average_losses = nancumsum_length_n(simple_losses, nn) / nn
        RSI_pt1 = average_gains/np.maximum(1., (average_gains+average_losses))-.5
        RSI_pt1 = np.where(np.isnan(RSI_pt1), 0., RSI_pt1)
        zdf[f'RSI1_{nn}'] = np.reshape(RSI_pt1,-1,order="F")
        new_kern_names += [f"RSI1_{nn}_{k}" for k in kern_names]
        apply_kernels(X, RSI_pt1, list_of_kernels2, col_count, num_dates_to_drop_from_tail=0, num_dates_to_output=num_dates,mode='je')
        col_count += len(list_of_kernels2)

    zdf2 = pd.concat([zdf, pd.DataFrame(X)],ignore_index=True,axis=1)
    zdf2.columns=list(zdf.columns)+new_kern_names
    return zdf2

def get_Xy_momentum2kernel_v2(
    ln_tris,
    fwd = 10,
    max_kernel_length = 60,
    nn_list = [1,3,5,10,20],
    dead_ones_dict = {},
    omit_fwd_rows = True,
):
    # suppose ln_tris has rows 0 : N   (ie N+1 in total in the input)
    delta_ln_tris = ln_tris.diff().iloc[1:]   #rows 1 : N, index = date   row i = orig row i - orig row i-1
    yln_tris = ln_tris.copy()
    for ticker in dead_ones_dict.keys():
        yln_tris.loc[yln_tris.index>=pd.to_datetime(dead_ones_dict[ticker]['last_price_change']).date(),ticker] = (
            np.log(dead_ones_dict[ticker]['final_mkt_cap'])
        )
    ydelta_ln_tris = yln_tris.diff(fwd).iloc[1:]   #rows 1 : N, index = date   row i = orig row i - orig row i-fwd
    N = delta_ln_tris.shape[0]
    num_tickers = delta_ln_tris.shape[1]
    num_dates = N-max_kernel_length+1-fwd
    if omit_fwd_rows: num_fwd_rows = 0
    else: num_fwd_rows = fwd

    list_of_kernels2, kern_names =  get_list_of_kernels(nn_list)
    num_kernels = len(list_of_kernels2)
    X = np.zeros(((num_dates+num_fwd_rows)*num_tickers,num_kernels*2))  # *2 because each kernel used twice
    # X is the output array we are trying to fill
    # a reference is passed into this function and the array is altered inside the function (not really necessary to pass it)
    # x is the input file (delta_ln_tris)
    # function gets the convolution of each kernel with each column of x and then reshapes the results for each kernel into
    # one long column of X
    # def apply_kernels(X, x, kernels, k_offset,fwd,num_dates):
    #     num_kernels = len(kernels)
    #     for k in range(num_kernels):
    #         kernel = kernels[k]
    #         zz = np.apply_along_axis(np.convolve, 0, x, kernel,mode="valid")
    #         zz = zz[-fwd-num_dates:-fwd]
    #         X[:,k+k_offset] = np.reshape(zz,-1,order="F")

    apply_kernels(X,delta_ln_tris.values,list_of_kernels2,0,num_dates_to_drop_from_tail=fwd-num_fwd_rows,
                                                                    num_dates_to_output=num_dates+num_fwd_rows)
    apply_kernels(X,(delta_ln_tris.values>0)*0.5
                   +(delta_ln_tris.values>=0)*0.5-0.5,list_of_kernels2,num_kernels,num_dates_to_drop_from_tail=fwd-num_fwd_rows,
                                                                                            num_dates_to_output=num_dates+num_fwd_rows)

    y = ydelta_ln_tris.values[-num_dates:]
    if num_fwd_rows>0:  # fill with nans to align with X
        y_xtn = np.empty((num_fwd_rows, y.shape[1])) * np.nan
        y = np.r_[y,y_xtn]
    y = np.reshape(y,-1,order="F")
    if -fwd+num_fwd_rows == 0:
        zdf = ln_tris.iloc[-num_dates-fwd:]
    else:
        zdf = ln_tris.iloc[-fwd-num_dates:-fwd+num_fwd_rows]
    dates = list(zdf.index) * num_tickers
    z2d = zdf.values
    z = np.reshape(z2d,-1,order="F")

    kern_names = [f"amt{k}" for k in kern_names]+[f"dir{k}" for k in kern_names]
    ticks = [[t]*(num_dates+num_fwd_rows) for t in ln_tris.columns]
    ticks2 = [x for xs in ticks for x in xs]

    zdf = pd.DataFrame(np.c_[dates, ticks2, z,y,X],columns=["date","ticker",
    "z","y"]+kern_names).round(6)

    return X, y, kern_names, zdf, list_of_kernels2

def get_Xy_momentum2kernel(
    ln_tris,
    fwd = 10,
    max_kernel_length = 60,
    nn_list = [1,3,5,10,20],
    dead_ones_dict = {},
):
    delta_ln_tris = ln_tris.diff().iloc[1:]
    yln_tris = ln_tris.copy()
    for ticker in dead_ones_dict.keys():
        yln_tris.loc[yln_tris.index>=pd.to_datetime(dead_ones_dict[ticker]['last_price_change']).date(),ticker] = (
            np.log(dead_ones_dict[ticker]['final_mkt_cap'])
        )
    ydelta_ln_tris = yln_tris.diff(fwd).iloc[1:]
    N = delta_ln_tris.shape[0]
    num_tickers = delta_ln_tris.shape[1]
    num_dates = N-max_kernel_length+1-fwd

    list_of_kernels2, kern_names =  get_list_of_kernels(nn_list)
    num_kernels = len(list_of_kernels2)
    X = np.zeros((num_dates*num_tickers,num_kernels*2))  # *2 because each kernel used twice
    # X is the output array we are trying to fill
    # a reference is passed into this function and the array is altered inside the function (not really necessary to pass it)
    # x is the input file (delta_ln_tris)
    # function gets the convolution of each kernel with each column of x and then reshapes the results for each kernel into
    # one long column of X
    # def apply_kernels(X, x, kernels, k_offset,fwd,num_dates):
    #     num_kernels = len(kernels)
    #     for k in range(num_kernels):
    #         kernel = kernels[k]
    #         zz = np.apply_along_axis(np.convolve, 0, x, kernel,mode="valid")
    #         zz = zz[-fwd-num_dates:-fwd]
    #         X[:,k+k_offset] = np.reshape(zz,-1,order="F")

    apply_kernels(X,delta_ln_tris.values,list_of_kernels2,0,num_dates_to_drop_from_tail=fwd,num_dates_to_output=num_dates)
    apply_kernels(X,(delta_ln_tris.values>0)*0.5
                   +(delta_ln_tris.values>=0)*0.5-0.5,list_of_kernels2,num_kernels,num_dates_to_drop_from_tail=fwd,num_dates_to_output=num_dates)

    y = ydelta_ln_tris.values[-num_dates:]
    y = np.reshape(y,-1,order="F")
    z = ln_tris.values[-fwd-num_dates:-fwd]
    z = np.reshape(z,-1,order="F")

    kern_names = [f"amt{k}" for k in kern_names]+[f"dir{k}" for k in kern_names]
    dates = list(ln_tris.index[-fwd-num_dates:-fwd]) * num_tickers
    ticks = [[t]*num_dates for t in ln_tris.columns]
    ticks2 = [x for xs in ticks for x in xs]

    zdf = pd.DataFrame(np.c_[dates, ticks2, z,y,X],columns=["date","ticker",
    "z","y"]+kern_names).round(6)

    return X, y, kern_names, zdf, list_of_kernels2

def get_list_of_kernels(nn_list, types=["avg","decay","dnUP","DNup"],prefix=""):
    kern_names = []
    list_of_kernels = []
    for nn in nn_list:
        if "avg" in types: 
            kern = np.ones(nn)
            list_of_kernels.append(kern)
            kern_names.append(f"{prefix}avg{nn}")
        if nn > 1:
            # exponential decay
            if "decay" in types: 
                kern = np.exp(np.array(range(nn))/10)
                list_of_kernels.append(kern)
                kern_names.append(f"{prefix}decay{nn}")
            # down then up, DNup means down for first 2/3rds, up for last 1/3rd
            if "dnUP" in types: 
                kern = 2/3.-(np.array(range(nn))/nn)-.5/nn
                list_of_kernels.append(kern)
                kern_names.append(f"{prefix}dnUP{nn}")
            if "DNup" in types: 
                kern = 1/3.-(np.array(range(nn))/nn)-.5/nn
                list_of_kernels.append(kern)
                kern_names.append(f"{prefix}DNup{nn}")
    list_of_kernels2 = [kern/np.abs(kern).sum() for kern in list_of_kernels]
    return list_of_kernels2, kern_names

def apply_kernels(X, x, kernels, k_offset,num_dates_to_drop_from_tail,num_dates_to_output, mode="valid"):
    assert x.shape[1] * num_dates_to_output == X.shape[0]
    num_kernels = len(kernels)
    for k in range(num_kernels):
        kernel = kernels[k]
        if mode == 'je':
            zz = np.apply_along_axis(np.convolve, 0, x, kernel, mode="full")
            zz = zz[:-len(kernel)+1]
        else:
            zz = np.apply_along_axis(np.convolve, 0, x, kernel, mode=mode)
        if num_dates_to_drop_from_tail==0:
            zz = zz[-num_dates_to_output:]
        else:
            zz = zz[-num_dates_to_drop_from_tail-num_dates_to_output:-num_dates_to_drop_from_tail]
        X[:,k+k_offset] = np.reshape(zz,-1,order="F")
    return 

import tensorflow as tf
from tensorflow import keras
def get_dense_model(num_features, layer_sizes, random_seed=42, drop_out_rate=None, activation='tanh', loss= 'huber', optimizer=tf.keras.optimizers.SGD(learning_rate=0.02), metrics=[]):
    keras.utils.set_random_seed(random_seed)
    input_layer = keras.layers.Input(shape=[num_features],name='input')
    layer=input_layer
    if drop_out_rate: layer = keras.layers.Dropout(rate=drop_out_rate)(layer)
    for nnn in layer_sizes:
        layer = keras.layers.Dense(nnn, activation=activation)(layer)
        if drop_out_rate: layer = keras.layers.Dropout(rate=drop_out_rate)(layer)
    output_layer = keras.layers.Dense(1, activation=activation)(layer)

    model = keras.models.Model(inputs=input_layer, outputs=output_layer)
    model.compile(
                loss= loss,
                optimizer=optimizer,
                metrics=metrics,
                )    
    return model

def get_test_preds_train_monthly(model, zd, start_int_month, end_int_month, e):
    test_preds = pd.DataFrame()
    ym = start_int_month
    nulls_mask = 1-zd.isna().any(axis=1)
    while ym < end_int_month:
        zd_train = zd.loc[((zd.int_month)== ym)&(nulls_mask==1)]
        train_x = np.array(zd_train.iloc[:,4:-1]).astype('float32')
        train_y = np.array(zd_train.y).astype('float32')

        historyx = model.fit(train_x, train_y, epochs=e, verbose=0, batch_size=600000,)
    #                        validation_data=(test_x,test_y))
        # get next month preds
        zd_test = zd.loc[(zd.int_month)== ym+1]
        test_x = np.array(zd_test.iloc[:,4:-1]).astype('float32')
        temp_df = zd_test[["date","ticker","y"]].copy()
        temp_df['pred']  = model.predict(test_x,verbose = 0)
        test_preds = pd.concat([test_preds,temp_df],axis=0)
        ym += 1
    return test_preds

def get_test_preds_month_by_month(model, zd, start_int_month, end_int_month, e, quantile_list, quantile_lookback_rows):
    pred_quantiles_through_time = np.zeros((end_int_month-start_int_month+1,len(quantile_list))) 

    train_preds, test_preds = pd.DataFrame(),pd.DataFrame()
    ym = start_int_month
    while ym < end_int_month:
        zd_train = zd.loc[(zd.int_month)== ym]
        train_x = np.array(zd_train.iloc[:,4:-1]).astype('float32')
        train_y = np.array(zd_train.y).astype('float32')

        historyx = model.fit(train_x, train_y, epochs=e, verbose=0, batch_size=600000,)
    #                        validation_data=(test_x,test_y))
        # get train preds
        temp_df = zd_train[["date","ticker","y"]].copy()
        temp_df['pred']  = model.predict(train_x,verbose = 0)
        train_preds = pd.concat([train_preds,temp_df],axis=0)
        pred_quantiles_through_time[ym-start_int_month+1] = train_preds.pred.iloc[-quantile_lookback_rows:].quantile(quantile_list)

        # get next month preds
        zd_test = zd.loc[(zd.int_month)== ym+1]
        test_x = np.array(zd_test.iloc[:,4:-1]).astype('float32')
        temp_df = zd_test[["date","ticker","y"]].copy()
        temp_df['pred']  = model.predict(test_x,verbose = 0)
        test_preds = pd.concat([test_preds,temp_df],axis=0)
        ym += 1
    return test_preds, pred_quantiles_through_time

# given 2d array, gives ranks of entries in each row as integers (0 is largest)
def get_simple_row_ranks(numpy_2d):
    numpy_2d_size = numpy_2d.size
    sortorder = np.argsort(numpy_2d,axis=-1)  #.flatten()??? this doesn't work as is because sortorder is 2d
    ranks = np.empty_like(sortorder)
    ranks[sortorder] = range(numpy_2d_size)
    ranks = numpy_2d_size - ranks -1
    return ranks.reshape(numpy_2d.shape[0],-1)[-1]/numpy_2d_size

# given 2d array, gives ranks of entries in final row as floats in range [0,1) 0 means the largest
def get_final_row_ranks(numpy_2d_in, fillna_with=None, return_final_row_only=True, return_first_row_only=False):
    ''' not nan friendly - nans treated as largest value and get rank 0 (after the flip at the end)'''
    if fillna_with:
        numpy_2d = np.nan_to_num(numpy_2d_in, nan=fillna_with)
    else:
        numpy_2d = numpy_2d_in

    numpy_2d_size = numpy_2d.size
    #this gives the indices in input array of the first second third etc.. entries (first being smallest)
    sortorder = np.argsort(numpy_2d,axis=None)  
    ranks = np.empty_like(sortorder)
    # suppose third entry in numpy_2d is the biggest
    # then sortorder[0] will be 2 (python numbering)
    # wnat rank of third item to be 0 (python numbering) so...
    ranks[sortorder] = range(numpy_2d_size) #this flips argsort into ranks (rank 0=smallest)
    # flip ranks so that largest has rank 0 (eg if there are N entries, before this step largest
    # has rank N-1, afterwards it's  N - (N-1) - 1 = 0)
    ranks = numpy_2d_size - ranks -1
    # only want ranks for bottom row, so return to original shape and return final row; rescale to [0,1)
    ranks_2d = ranks.reshape(numpy_2d.shape[0],-1)/numpy_2d_size
    if return_first_row_only: return ranks_2d[0]
    if return_final_row_only: return ranks_2d[-1]
    return ranks_2d

def get_3d_ranks_array(df_preds_list, df_ys, lookback_period=100):
    ''' beware these return ranks for preceeding row - doubt this is what you want'''
    #                           num dates    num models        num tickers
    ranks_array_3d = np.empty((len(df_ys),len(df_preds_list),df_ys.shape[1]))
    for row_num in range(len(df_ys)):
      if row_num > lookback_period:  
        ranks_array = np.empty((len(df_preds_list),df_ys.shape[1]))
        for idx, df_preds in enumerate(df_preds_list):
            idxranks = get_final_row_ranks(df_preds.iloc[row_num-lookback_period:row_num].values) #<- excludes "current" row
            ranks_array[idx] = idxranks
        ranks_array_3d[row_num] = ranks_array
    return ranks_array_3d.transpose([1,0,2])

def get_2d_ranks_array(df_preds, df_ys, lookback_period=100):
    ''' beware these return ranks for preceeding row - doubt this is what you want'''
    #                           num dates    num tickers
    ranks_array_2d = np.empty((len(df_ys),df_ys.shape[1]))
    ranks_array_2d[:] = np.nan
    for row_num in range(len(df_ys)):
      if row_num > lookback_period:  
        ranks_array = get_final_row_ranks(df_preds.iloc[row_num-lookback_period:row_num].values) #<- excludes "current" row
        ranks_array_2d[row_num] = ranks_array
    return ranks_array_2d

def preds_to_ranks(preds_3d, lookback_period=100, fillna_with=None):
    #                           num dates    num models        num tickers
    num_models  = preds_3d.shape[0]
    num_dates   = preds_3d.shape[1]
    num_tickers = preds_3d.shape[2]
    ranks_array_3d = np.ones_like(preds_3d,dtype=float)
    for model_num in range(num_models):
        for dn in range(num_dates):
            date_num = dn+1
            if date_num >= lookback_period:  
                bit = preds_3d[model_num, date_num-lookback_period:date_num]
                bob = get_final_row_ranks(bit, fillna_with=fillna_with)
                ranks_array_3d[model_num, dn] = bob
    return ranks_array_3d

def ranks_to_selections(ranks_3d, threshold, default_to_final_col=True):
    selections_3d = (ranks_3d < threshold)*1
    assert np.isnan(selections_3d).sum()==0
    true_selections_counts = selections_3d.sum(-1)
    if default_to_final_col: selections_3d[:,:,-1] += (selections_3d.sum(2)==0)*1
    return selections_3d, true_selections_counts

def selections_to_returns(selections_3d, indiv_profits_2d):
    #                                  (D,T)      (M+1,D,T)        (M+1,D) - sum over tickers
    avgret_byday = ((np.nansum((indiv_profits_2d * selections_3d), axis=2) 
                    / np.maximum(1,np.nansum(selections_3d,axis=2))).T)  # transposed to (D,M+1) 
    return avgret_byday

def get_model_performance(df_preds_list,indiv_profits_df,ys_df,
    rank_threshold = .05,
    lookback_period=100,):
    preds_3d = np.array(df_preds_list)    #(M,D,T)
    fillna_value = np.nanmin(preds_3d) # replace with min so get ranked last rather than first!
    ranks_3d = preds_to_ranks(preds_3d, lookback_period=lookback_period, fillna_with=fillna_value)
    selections_3d, true_selections_counts = ranks_to_selections(ranks_3d, threshold=rank_threshold)
    indiv_profits_2d = indiv_profits_df.values
    returns_byday = selections_to_returns(selections_3d, indiv_profits_2d)
    cossim_byday = (cos_sim_3d(preds_3d, ys_df.values)).T

    return preds_3d, selections_3d, indiv_profits_2d, returns_byday, cossim_byday, true_selections_counts

def get_combo_performance2(preds_3d, selections_3d, indiv_profits_2d, returns_byday, cossim_byday, 
    ys_df,
    rank_threshold = .05,
    lookback_period=100,
    scores_averaging_period=20,
    num_best_models_to_use = [1,3,5],
    votes_thresholds = [3,5,8],
    return_combo_selections = False,
    ):

    D = ys_df.shape[0]
    T = ys_df.shape[1]

    movavg_returns_byday = nancumsum_length_n(returns_byday, scores_averaging_period)/scores_averaging_period
    movavg_cossim_byday = nancumsum_length_n(cossim_byday, scores_averaging_period)/scores_averaging_period

    def pick_best_byrow(scores_2d, num_to_choose):
        posn_of_nth = np.argsort(-scores_2d)[:,num_to_choose]
        amt_of_nth = scores_2d[range(scores_2d.shape[0]), posn_of_nth][:, None]
        return (scores_2d >= amt_of_nth)*1

    num_combos = len(num_best_models_to_use)*2 #+ len(votes_thresholds)
    combo_preds_3d = np.zeros((num_combos,D,T))
    combo_num = 0
    for num_to_choose in num_best_models_to_use:
        for scores_2d in [movavg_cossim_byday,movavg_returns_byday]:
            selections = pick_best_byrow(scores_2d, num_to_choose).T[:,:,None]            # (M, D, 1)
            combo_preds = (preds_3d * selections).sum(0)                                  # (D, T)
            combo_preds_3d[combo_num] = combo_preds
            combo_num += 1
    #selections[-5:]

    combo_ranks_3d = preds_to_ranks(combo_preds_3d, lookback_period=lookback_period)
    combo_selections_3d, true_combo_selections_counts = ranks_to_selections(combo_ranks_3d, threshold=rank_threshold)

    combo_selections_3d_xtn = np.zeros((len(votes_thresholds),D,T))
    combo_num = 0
    for votes_threshold in votes_thresholds:
            combo_selections_3d_xtn[combo_num] = (selections_3d.sum(0)>votes_threshold)
            combo_num += 1
    true_combo_selections_counts_xtn = combo_selections_3d_xtn.sum(-1)
    combo_selections_3d_xtn[:,:,-1] += (combo_selections_3d_xtn.sum(2)==0)*1
    combo_selections_3d          = np.r_[combo_selections_3d,          combo_selections_3d_xtn]
    true_combo_selections_counts = np.r_[true_combo_selections_counts, true_combo_selections_counts_xtn]

    combo_returns_byday = selections_to_returns(combo_selections_3d, indiv_profits_2d)
    combo_cossim_byday = (cos_sim_3d(combo_preds_3d, ys_df.values)).T

    if return_combo_selections:
        return combo_returns_byday, combo_cossim_byday, true_combo_selections_counts, combo_selections_3d
    else:
        return combo_returns_byday, combo_cossim_byday, true_combo_selections_counts

def get_combo_performance(df_preds_list,indiv_profits_df,ys_df,models_not_combos=False,
    rank_threshold = .05,
    lookback_period=100,
    scores_averaging_period=20,
    num_best_models_to_use = [1,3,5],
    votes_thresholds = [3,5,8]):

    D = ys_df.shape[0]
    T = ys_df.shape[1]

    preds_3d = np.array(df_preds_list)
    ranks_3d = preds_to_ranks(preds_3d, lookback_period=lookback_period)
    selections_3d, true_selections_counts = ranks_to_selections(ranks_3d, threshold=rank_threshold)
    indiv_profits_2d = indiv_profits_df.values
    returns_byday = selections_to_returns(selections_3d, indiv_profits_2d)
    cossim_byday = (cos_sim_3d(preds_3d, ys_df.values)).T

    if models_not_combos:
        return returns_byday, cossim_byday, true_selections_counts

    movavg_returns_byday = nancumsum_length_n(returns_byday, scores_averaging_period)/scores_averaging_period
    movavg_cossim_byday = nancumsum_length_n(cossim_byday, scores_averaging_period)/scores_averaging_period

    def pick_best_byrow(scores_2d, num_to_choose):
        posn_of_nth = np.argsort(-scores_2d)[:,num_to_choose]
        amt_of_nth = scores_2d[range(scores_2d.shape[0]), posn_of_nth][:, None]
        return (scores_2d >= amt_of_nth)*1

    num_combos = len(num_best_models_to_use)*2 #+ len(votes_thresholds)
    combo_preds_3d = np.zeros((num_combos,D,T))
    combo_num = 0
    for num_to_choose in num_best_models_to_use:
        for scores_2d in [movavg_cossim_byday,movavg_returns_byday]:
            selections = pick_best_byrow(scores_2d, num_to_choose).T[:,:,None]            # (M, D, 1)
            combo_preds = (preds_3d * selections).sum(0)                                  # (D, T)
            combo_preds_3d[combo_num] = combo_preds
            combo_num += 1
    #selections[-5:]

    combo_ranks_3d = preds_to_ranks(combo_preds_3d, lookback_period=lookback_period)
    combo_selections_3d, true_combo_selections_counts = ranks_to_selections(combo_ranks_3d, threshold=rank_threshold)

    combo_selections_3d_xtn = np.zeros((len(votes_thresholds),D,T))
    combo_num = 0
    for votes_threshold in votes_thresholds:
            combo_selections_3d_xtn[combo_num] = (selections_3d.sum(0)>votes_threshold)
            combo_num += 1
    true_combo_selections_counts_xtn = combo_selections_3d_xtn.sum(-1)
    combo_selections_3d_xtn[:,:,-1] += (combo_selections_3d_xtn.sum(2)==0)*1
    combo_selections_3d          = np.r_[combo_selections_3d,          combo_selections_3d_xtn]
    true_combo_selections_counts = np.r_[true_combo_selections_counts, true_combo_selections_counts_xtn]

    combo_returns_byday = selections_to_returns(combo_selections_3d, indiv_profits_2d)
    combo_cossim_byday = (cos_sim_3d(combo_preds_3d, ys_df.values)).T

    return combo_returns_byday, combo_cossim_byday, true_combo_selections_counts


def get_excess_returns_since(returns_byday_array, df_indiv_profits, min_year=2022):
    index_returns = df_indiv_profits.iloc[:,-1:].values
    excess_returns = returns_byday_array - index_returns
    excess_returns_df = pd.DataFrame(excess_returns,index=df_indiv_profits.index).reset_index(drop=False)
    excess_returns_df['year'] = excess_returns_df.date.dt.year
    excess_returns_df = excess_returns_df.loc[(excess_returns_df.year>=min_year)]
    return excess_returns_df

#############################################################################################################
# ANALYSE test_preds functions
#############################################################################################################

def get_monthly_returns_from_preds_above_thresh(test_preds, preds_col, q_thresh, 
                                                pick_if_below=False,
                                                num_months_prior=0):
    get_returns_from_preds_above_thresh(test_preds, preds_col, q_thresh, 
                                        pick_if_below=pick_if_below,
                                        num_months_prior=num_months_prior,
                                        temp_col_name="temp")
    monthly_totals = test_preds.groupby('int_month')[['y','temp']].mean()
    monthly_totals['temp'] = monthly_totals['temp'] - monthly_totals.y
    return monthly_totals

def get_returns_from_preds_above_thresh(test_preds, preds_col, q_thresh, 
                                        pick_if_below=False,
                                        num_months_prior=0,
                                        temp_col_name="temp"):
    # picks are rows (date/ticker) where model pred is in top quantile for the month
    if num_months_prior == 0:
        monthly_quantiles = test_preds['int_month'].map(
                test_preds.groupby('int_month')[preds_col].quantile(q_thresh).to_dict()) #quantile ignores nans
    else:
        monthly_quantiles_dict={}
        for im in test_preds.int_month.unique():
            monthly_quantiles_dict[im] = (test_preds.loc[(test_preds.int_month<im)
                                                        &(test_preds.int_month>=im-num_months_prior),preds_col]
                                                   .quantile(q_thresh))
        monthly_quantiles = test_preds['int_month'].map(monthly_quantiles_dict)
    if pick_if_below: test_preds[temp_col_name] = np.where(test_preds[preds_col]<monthly_quantiles,test_preds['y'],np.nan)
    else: test_preds[temp_col_name] = np.where(test_preds[preds_col]>monthly_quantiles,test_preds['y'],np.nan)
    return 

#############################################################################################################
# candles data
#############################################################################################################

def candles_add_time_of_day_features(source_arr, df_time_of_day):
    '''
    df_time_of_day is just list of all minutes in the day aligned with dim 0 of the diffs_arr (source_arr)
    time features are calculated in here (alters df passed in)
    and appended to source_arr as new layers in the final dimension
    '''
    df_time_of_day['elapsed'] = range(df_time_of_day.shape[0])
    df_time_of_day['pre10am'] = np.minimum(df_time_of_day.elapsed,30)
    df_time_of_day['pre_lunch'] = (np.minimum(df_time_of_day.elapsed,30*5)-df_time_of_day.pre10am)
    df_time_of_day['lunch'] = (np.minimum(df_time_of_day.elapsed,30*9)-df_time_of_day.pre10am-df_time_of_day.pre_lunch)
    df_time_of_day['pm'] = (np.minimum(df_time_of_day.elapsed,30*13)-df_time_of_day.pre10am-df_time_of_day.pre_lunch-df_time_of_day.lunch)
    df_time_of_day['close'] = (np.minimum(389-df_time_of_day.elapsed,30))
    # rescale
    df_time_of_day['pre10am'] /= 30
    df_time_of_day['pre_lunch'] /= 120
    df_time_of_day['lunch'] /= 120
    df_time_of_day['pm'] /= 120
    df_time_of_day['close'] /= 30
    time_thing = np.zeros((source_arr.shape[1],source_arr.shape[0],5),dtype=source_arr.dtype)
    time_thing[:] = df_time_of_day.iloc[:,-5:].values
    assert list(df_time_of_day.iloc[:,-5:].columns) == [
        'pre10am',
        'pre_lunch',
        'lunch',
        'pm',
        'close',
    ], 'oops time columns gone wrong'
    return np.concatenate((source_arr, np.transpose(time_thing,(1,0,2))), axis=2)

def candles_standardise_for_X(source_arr, train_mask):
    '''
    source_arr dims still time of day / date/ticker / channel
    mask to be applied along dim1 to get standardisation params
    '''

    train_arr = source_arr[:,train_mask,:]
    # for X: standardise all the inputs using train_arr columns only
    a = (source_arr-np.nanmean(train_arr,(0,1)) )/np.nanstd(train_arr,(0,1))
    np.nan_to_num(a, copy=False, nan=0.0, posinf=None, neginf=None)  #overwrites nans with zeros
    return a

def candles_get_X_Y_data(source, col_mask, y_config, x_config=None):
    '''
    requirement for "source" is that [:,:,-1] slice is unstandardised y (target) values

    first step is to apply mask to filter on date/ticker and transpose so that dimensions are:
        dim 0 = different "risks" (date/ticker combinations)
        dim 1 = time of day
        dim 2 = channel
    this gives you XY
    
    what can config do?

    simplest choice for X is X = XY[:,:-1,:-1] - ie always drop final minute (as there is no response)
                                                    and always drop final channel (which is for y)
    config should let you pick a list of channels as well
    eg X = XY[:,:-1,:-1][:,:,X_channel_list]

    Y can be either 
    a) sum of targets from "now" for the next {n} time periods, or
    b) a derivative of a) (eg {x} if {a} {>} {threshold} (else 0)) - 2 params + sign + underlying

    example config
    "config_name":
        "X_channel_list": [0,1,2]    (or zero length list to keep all)
        "Y_defs":[
            {"row": 0,
             "mins_fwd": 999,  #999 will be limited to total len of time of day dimension
            },
            {"row": 1,
             "calc_from": 0,
             "threshold": 0.01,
             "direction": ">",  # accept ">" or "<"
             "multiplier": 0.1,
            },
        ]


    '''

    # source dimensions: (time, ticker x  date, data type (close-open, close-max, close-min, vol as % avg vol))
    not_done = True
    if x_config:
        if len(x_config)>0:
            X_channel_list=x_config+[-1]
            XY = np.transpose(source[:,col_mask][:,:,X_channel_list],(1,0,2))
            not_done = False
    if not_done: XY = np.transpose(source[:,col_mask,:],(1,0,2))

    # XY dimensions: (ticker x  date(filtered by mask), time, data type)
    np.random.shuffle(XY)  # shuffles on first dimension - ie ticker/date
    X = XY[:,:-1,:-1]        # drop final time step for X since there is no Y to go with it

    num_Y_channels = len(y_config)
    Y = np.zeros((X.shape[0],X.shape[1],num_Y_channels),dtype=X.dtype)
    ln_price_diffs = XY[:,:,-1] #use final data type for Y - still in original scale
    paddings = np.zeros_like(ln_price_diffs)
    padded_ln_price_diffs = np.c_[ln_price_diffs,paddings]
    cuml_ln_price_diffs = np.cumsum(padded_ln_price_diffs,axis=1)
    N2 = X.shape[1]
    for idx, config in enumerate(y_config):
        assert config['row'] == idx , f"row number wrong idx={idx}"
        if "calc_from" not in config.keys():
            t = config['mins_fwd']
            if t > XY.shape[1]: t = XY.shape[1]
            Y[:,:,idx] = cuml_ln_price_diffs[:, t: t+N2] - cuml_ln_price_diffs[:,:N2]
        else:
            c = config['calc_from']
            assert c < idx , f"calc from too soon, idx={idx}"
            threshold = config["threshold"]
            direction = config["direction"]
            multiplier = config["multiplier"]
            if direction == '>':
                Y[:,:,idx] = (Y[:,:,c]>threshold)*multiplier
            else:
                Y[:,:,idx] = (Y[:,:,c]<threshold)*multiplier
    return X,Y

def candles_build_model(model_config, num_x_channels, num_y_channels):
    '''
    example config
    "model_name":[
            {"type": "Conv1D",
             "params": {
             "filters": 20,"kernel_size": 3,
             "strides": 1,"padding": "valid",
             }
            },
            {"type": "Conv1D",
             "params": {
             "filters": 20,"kernel_size": 3,
             "strides": 1,"padding": "valid",
             "dilation_rate": 3, 
             }
            },
            {"type": "Conv1D",
             "params": {
             "filters": 20,"kernel_size": 3,
             "strides": 1,"padding": "valid",
             "dilation_rate": 9, 
             }
            },
        ]
    '''
    input_layer = keras.layers.Input(shape=[None, num_x_channels],name='seq_input')
    layer=input_layer
    for layer_config in model_config:
        if layer_config['type']=="Conv1D":
            layer=keras.layers.Conv1D(**layer_config['params'])(layer)
        if layer_config['type']=="LSTM":
            layer=keras.layers.LSTM(**layer_config['params'])(layer)
        if layer_config['type']=="GRU":
            layer=keras.layers.GRU(**layer_config['params'])(layer)
    output_layer=keras.layers.Dense(num_y_channels)(layer)
    model = keras.models.Model(inputs=input_layer, outputs=output_layer)
    return model

def candles_some_stats(zzz,yyy,ptile_list = [1,2,10,25,50,75,90,98,99], scaling_factor=100, 
                       time_slots={"all":(None,None)}):
    '''
    given preds for one output channel (zzz) and targets for all channels (yyy)
    calculate average actual response for preds above or below extreme percentiles
    returns list of dicts suitable for converting to dataframe
    ptile of 50 returns mean!
    '''
    ptile_levels_list = list(np.percentile(zzz,ptile_list))
    outl = []
    for idx, ptile in enumerate(ptile_list):
        ptile_level = ptile_levels_list[idx]
        for k,v in time_slots.items():
            v0, v1 = v
            outd = dict(ptile=ptile, threshold=ptile_level, time_slot=k)
            for chany in range(yyy.shape[2]):
                if ptile == 50:   score = np.nanmean(yyy[:,:,chany][:,v0:v1])*scaling_factor
                elif ptile  < 50: score = np.nanmean(np.where(zzz<ptile_level ,yyy[:,:,chany],np.nan)[:,v0:v1])*scaling_factor
                else:             score = np.nanmean(np.where(zzz>ptile_level ,yyy[:,:,chany],np.nan)[:,v0:v1])*scaling_factor
                outd[f'score_{chany}']=score
            outl.append(outd)
    return outl

def candles_stack_stats(zz,yyy,y_channel_names,time_slots={}):
    '''
    given preds for all output channels (zz) and targets for all channels (yyy)
    iteratively call some_stats above to get average responses for each pred channel extremity
    '''
    time_slots["all"]= (None,None)
    dfl = []
    for chanx in list(range(zz.shape[2])) + ['sum']:
        if chanx == 'sum':
            outl = candles_some_stats(np.sum(zz,axis=2),yyy,time_slots=time_slots)
        else:
            outl = candles_some_stats(zz[:,:,chanx],yyy,time_slots=time_slots)
        df_outl = pd.DataFrame(outl)
        df_outl.columns=['ptile','threshold','time_slot'] + y_channel_names
        if chanx == 'sum':
            df_outl['pred_channel'] = "sum"
        else:
            df_outl['pred_channel'] = y_channel_names[chanx]
        dfl.append(df_outl)
    return pd.concat(dfl,axis=0)
