"""banding

Contents:
  j_grouper(data, binned_x_factor_col_name, 
                  weight_field_col_name   , 
                  amounts_fields_col_names)
  Create grouped dataframe for charting - binned x must already exist in data

  j_plotter(grp_data, etc...
  Take data from j_grouper and create plot

  j_band_to_mask(pd_Series, banding)
  Input single row from banding rules and raw "x" col, output mask of matching rows

  def j_band1(pd_Series,lump_threshold=0.05)
  initial rough banding that isolates lumps > threshold

  j_band_to_cat_col(pd_Series, bandings)    return new_Series, bandings_, labels
  Applies banding rules to raw x col to produce categorical with "nicely" formatted labels
  Also returns annotated bandings object with labels added as a new col

  j_cut_row(pd_Series,num_levels,olb,oub,olb_op,oub_op)
  Used in recursively building the bandings object.  "Large" bands are fed to this function and split into
  "num_levels" using a quantile approach.  Returns new rows for the bandings object (to replace the row fed in)

  j_cut_loop(pd_Series, num_levels, bandings_)
  Calls j_cut_row to split down bands in the existing bandings_ split which contain high numbers of levels.  Logic 
  being that a quantile split will already have been done, but this will split out bands where there are a large 
  number of less common levels (eg with sum insured type factors)

  j_cut(pd_Series, num_levels, num_loops=3)
  Initial function to call to create a banding object.  First splits into num_levels quantiles, then calls 
  j_cut_loop num_loops times to split down the lumps.  Does not use j_band1 at all.   

  j_band2(pd_Series, num_levels,lump_threshold=0.05 )
  Initially uses j_band1 to find lumps, them splits twice with j_cut_loop.  
"""
#%%
##  Import packages  ##
#######################

import pandas as pd
import numpy as np
#from catboost import CatBoostRegressor, CatboostError, Pool
from random import sample

import matplotlib.pyplot as plt
#sys.path.append("/home/jonathan_edwards_sky_uk")
#from Diagnostics7a import *
import seaborn as sns
#from sklearn.inspection import PartialDependenceDisplay

import sys
if sys.platform != "win32":
  from google.cloud import storage
  import io
  storage_client = storage.Client()
  working_bucket = storage_client.get_bucket("lab_linus_working_files")
  model_bucket = storage_client.get_bucket("lab_linus_models")
else:
   working_bucket = None


def j_grouper(data, 
                  binned_x_factor_col_name, 
                  weight_field_col_name   , 
                  amounts_fields_col_names):
    """Converts line-by-line data into grouped for plotting (calcs weighted avgs for line data)

    Args:
        data (DataFrame): dataframe with line data as amounts not rates
                                     and weight values (single column)
                                     and pre-binned factor values
        binned_x_factor_col_name (str): column name to use for x axis bins
        amounts_fields_col_names (str): iterable of column names to show as lines 
                                        plot will show weighted average of these amounts using...
        weight_field_col_name (str):    column name to use for weights - will be plotted as bars
                                        and also used in weighted average calculation                               
    Returns:
        group_by dataframe - grouped by bins, shows total weights and w.avg amounts for each bin
    """

    cht_data = data[[binned_x_factor_col_name] + amounts_fields_col_names + [weight_field_col_name]].copy()
    grp = cht_data.groupby(binned_x_factor_col_name)[amounts_fields_col_names + [weight_field_col_name]].sum()
    # Get average of weighted predictions by weights per quantile
    for x in amounts_fields_col_names:
        grp[x] = grp[x] / grp[weight_field_col_name]
    return grp    

'''
example of how to use...
df_for_gg = df_q.copy()
df_for_gg['beds'] = df_for_gg.beds.astype(int)
df_for_gg['one'] = 1
weight_field_col_name = 'one'
num_bins_roughly=10
bin_kwargs={}
scale_to=None
col_name = "age"
split_by = "beds"
amounts_axis_title = "conversion"
weight_axis_title="exposure"
rotation = 90

gg,formatted_x_labels = spf.grouper_wrapper(col_name,df_for_gg,values_list=[weight_field_col_name]+amounts_fields_col_names,
                                        split_by=split_by,
                                        nice_bins_flag=True,nice_bins_tails=(.02,.98),nice_bins_centered=True,
                                        num_bins_roughly=num_bins_roughly,**bin_kwargs)
# gg returned with multi index in both col_name and split_by
# gz has these as columns and amounts replaced with weighted averages
gz = gg.fillna(0).reset_index()
for x in amounts_fields_col_names:
    gz[x] = gz[x] / gz[weight_field_col_name]
    if scale_to:
        scaler = df_for_gg[scale_to].sum() / df_for_gg[x].sum()
        gz[x] = gz[x] * scaler
spf.j_plotter_2way(gz, 
                  "bins", col_name, 
                  weight_field_col_name   , weight_axis_title,
                  amounts_fields_col_names, amounts_axis_title,
                  split_by = split_by,
                  save_filename=None, save_folder=None, save_bucket = working_bucket,  
                  figsize = (10,6), ylim_weight = None, ylim_amounts = None,  
                  reduce_xlabel = False, rotation = rotation,
                  #plotter_palette = None,
                  #plotter_markers=None,
                  #plotter_dashes =None,
                  )

'''
def j_plotter_2way(grp_data, 
                  binned_x_factor_col_name, x_axis_title, 
                  weight_field_col_name   , weight_axis_title,
                  amounts_fields_col_names, amounts_axis_title,
                  split_by = None,
                  save_filename=None, save_folder=None, save_bucket = working_bucket,  
                  figsize = (10,6), ylim_weight = None, ylim_amounts = None,  
                  reduce_xlabel = False, rotation = 0,
                  plotter_palette = None,
                  plotter_markers=['o'],
                  plotter_dashes =[''],
                  ):
    ''' 
    form of input data (grp_data):
        2 "index" columns (but in the body, not in the index)
            - binned_x_factor_col_name
            - split_by
        1 weight column
        multiple(possibly) amounts columns (already weighted averages)

    split by used as "hue" parameter to create separate lines/bars
    '''
    # create figure with twin y-axes
    sns.set_theme(style = "white")
    fig, ax1 = plt.subplots() # initializes figure and plots
    ax2 = ax1.twinx() # applies twinx to ax2, which is the second y axis. 

    sns.barplot(data=grp_data, x = binned_x_factor_col_name, y = weight_field_col_name, ax = ax1, hue = split_by, dodge=True, alpha=0.3) 
    for idx,y in enumerate(amounts_fields_col_names):
        marker = plotter_markers[idx % len(plotter_markers)]
        dashes = plotter_dashes[idx % len(plotter_dashes)]
        sns.lineplot(data=grp_data, x = binned_x_factor_col_name, y = y, 
                     marker = marker, dashes = dashes, hue = split_by, linewidth = 2, 
                     ax = ax2, legend=(idx==0),
                     palette="rocket",
                     ) 

    ax1.tick_params(axis = "x",rotation = rotation)
    ax1.set_xlabel(x_axis_title)
    ax1.set_ylabel(weight_axis_title)
    ax1.legend_.remove()
    ax2.set_ylabel(amounts_axis_title)
    
    if reduce_xlabel:
        for label in ax1.xaxis.get_ticklabels()[::2]:
            label.set_visible(False)
            
    if ylim_weight:
        ymin = ylim_weight[0]
        ymax = ylim_weight[1]
        ax1.set_ylim(ymin, ymax)

    if ylim_amounts:
      if len(ylim_amounts) == 2:
        ymin = ylim_amounts[0]
        ymax = ylim_amounts[1]
        ax2.set_ylim(ymin, ymax)
      else:
        ymin = ylim_amounts[0]
        ax2.set_ylim(bottom=ymin)

    fig.tight_layout()
    if save_filename:
        blob_path = save_folder + str(save_filename)
        save_img(save_bucket, blob_path)
  
    return 

def j_plotter(grp_data, 
                  binned_x_factor_col_name, x_axis_title, 
                  weight_field_col_name   , weight_label,
                  amounts_fields_col_names, amounts_labels, amounts_axis_title,
                  x_bin_labels = None,
                  save_filename=None, save_folder=None, save_bucket = working_bucket,  
                  figsize = (10,6), ylim_weight = None, ylim_amounts = None,  
                  reduce_xlabel = False, rotation = 0,
                  plotter_palette = None,
                  plotter_markers=None,
                  plotter_dashes =None,
                  ):
    """Generates plots to compare actual values vs prediction values

    Args:
        data (DataFrame): grouped data from grouper
        binned_x_factor_col_name (str): column name to use for x axis bins
        amounts_fields_col_names (str): iterable of column names to show as lines 
                                        plot will show weighted average of these amounts using...
        weight_field_col_name (str):    column name to use for weights - will be plotted as bars
                                        and also used in weighted average calculation                               
        save_folder (str): Folder to save plots. 
        save_filename (str): Filename to save plots
        save_bucket (google cloud storage bucket, optional): Bucket for savefolder. Defaults to working_bucket.
        rotation (int, optional): Degrees of rotation for x axis labels. Defaults to 0.
        reduce_xlabel (bool, optional): Removes every other tick label for the x axis. Defaults to False.
        figsize (tuple, optional): Size of figure. Defaults to (10,6).
        ylim_amounts(list, optional): y limit [min, max] for secondary axis (average value). If None, uses default values.
        ylim_weight(list, optional): y limit [min, max] for primary axis (total weight). If None, uses default values.

    Returns:
        group_by dataframe - grouped by bins, shows total weights and w.avg amounts for each bin
    """
    

    grp = grp_data
    
    grp_avg_amounts = grp.loc[:,amounts_fields_col_names].copy()
    grp_avg_amounts.reset_index(inplace = True)
    line_data = grp_avg_amounts.melt(id_vars = binned_x_factor_col_name)
    if x_bin_labels:
        line_data[binned_x_factor_col_name] = np.array(x_bin_labels)[line_data[binned_x_factor_col_name].cat.codes]
    else:
        line_data[binned_x_factor_col_name] = line_data[binned_x_factor_col_name].astype("str")

    # Get total weights for each group
#    bar_data = data.groupby(binned_x_factor_col_name)[[weight_field_col_name]].sum()
    bar_data = grp[[weight_field_col_name]].copy()
    bar_data.reset_index(inplace = True)

    if x_bin_labels:
        bar_data.loc[binned_x_factor_col_name] = np.array(x_bin_labels)[bar_data[binned_x_factor_col_name].cat.codes]
    else:
        bar_data[binned_x_factor_col_name] = bar_data[binned_x_factor_col_name].astype(str).to_numpy()
    # Plot
    sns.set_theme(style = "white")
    fig, ax1 = plt.subplots(figsize = figsize)

    ax1 = sns.barplot(x = binned_x_factor_col_name,
                        y = weight_field_col_name,
                        data = bar_data,
                        alpha = 0.3,
                        color = "blue"
                        )
    if reduce_xlabel:
        for label in ax1.xaxis.get_ticklabels()[::2]:
            label.set_visible(False)
            
    ax1.tick_params(axis = "x",
                    rotation = rotation
                )
    #ax1.set_xlabel(xlabel = labels)
    #ax1.legend(labels=[weight_label])
    ax1.set_ylabel(weight_label)
    plt.xlabel(x_axis_title)
    linewidth = 2
    if ylim_weight:
        ymin = ylim_weight[0]
        ymax = ylim_weight[1]
        ax1.set_ylim(ymin, ymax)

    ax2 = ax1.twinx()
    N = len(amounts_fields_col_names)
    if plotter_palette:
       plotter_palette_ = plotter_palette[:N]
    else:
       plotter_palette_ = None,
    if plotter_markers:
       plotter_markers_ = plotter_markers[:N]
    else:
       plotter_markers_ = None,
    if plotter_dashes:
       plotter_dashes_ = plotter_dashes[:N]
    else:
       plotter_dashes_ = None,
    ax2 = sns.lineplot(x = binned_x_factor_col_name,
                        y = "value",
                        hue = "variable",
                        palette = plotter_palette_,
                        style = "variable",
                        markers=plotter_markers_,
                        dashes =plotter_dashes_,
                        data = line_data,
                        linewidth = linewidth,
                        sort = False,
    )
#                        palette = palette)
#    ax2.legend(labels=amounts_labels)
#    ax2.set_ylabel(amounts_axis_title)
    L = ax2.legend()
    for a,b in zip(L.get_texts(),amounts_labels):
        a.set_text(b)
    ax2.set_ylabel(amounts_axis_title)
    if ylim_amounts:
      if len(ylim_amounts) == 2:
        ymin = ylim_amounts[0]
        ymax = ylim_amounts[1]
        ax2.set_ylim(ymin, ymax)
      else:
        ymin = ylim_amounts[0]
        ax2.set_ylim(bottom=ymin)

    fig.tight_layout()
    if save_filename:
        blob_path = save_folder + str(save_filename)
        save_img(save_bucket, blob_path)
  
    grp_avg_amounts[weight_field_col_name] = bar_data[weight_field_col_name]

    return grp_avg_amounts

def save_img(bucket, path):
    blob = bucket.blob(path)
    buf = io.BytesIO()
    plt.savefig(buf, format = "png")
    blob.upload_from_string(
        buf.getvalue(),
        content_type = "image/png"
    )
    buf.close()

def j_band_to_mask(pd_Series, banding):
  ''' 
  converts rules specified in "banding" into a mask on pd_Series
  '''
  gt,lb,lt,ub,x,y = banding
  mask = pd_Series == pd_Series
  if lb > -np.Inf:
    if gt == '(':
      mask = pd_Series > lb
    elif gt == '=':
      mask = pd_Series == lb
    else:
      mask = pd_Series >= lb
  if ub < np.Inf:
    if lt == ')':
      mask2 = pd_Series < ub
    elif lt == '=':
      mask2 = pd_Series == ub
    else:
      mask2 = pd_Series <= ub
    mask = mask & mask2
  return mask

def j_append_if_nonempty(pd_Series,banding,bandings_list):
  mask = j_band_to_mask(pd_Series, banding)
  if len(pd_Series[mask]) > 0:
    if pd_Series[mask].nunique() == 1:
        lump = pd_Series[mask].iloc[0]
        lump_banding = ('=',lump,'=',lump,0,0)
        bandings_list.append(lump_banding)
    else:
        bandings_list.append(banding)

def j_band1(pd_Series,lump_threshold=0.05):
  '''
  this function looks for individual levels of factor accounts for more than lump_threshold
  proportion of total value counts and creates a banding with these as isolated points
  output is a pandings dataframe  described by 
  lb/ub/etc... {lb = lower bound, lb_op = lower bound operation - ie either ">" or ">="}
  '''
  N = pd_Series.shape[0]
  ser = pd_Series.value_counts()/N
  lumps = pd.Series(ser[ser > lump_threshold].index).sort_values()

  lb = -np.Inf
  lb_op = '('
  bandings = []
  for lump in lumps:  
    banding = (lb_op,lb,')',lump,0,0)
    j_append_if_nonempty(pd_Series, banding,bandings)
#    if j_band_to_mask(pd_Series, banding).sum() > 0:
#        bandings.append(banding)

    lump_banding = ('=',lump,'=',lump,0,0)
    bandings.append(lump_banding)

    lb = lump
    lb_op = '('

  banding = ('(',lb,')',np.Inf,0,0)
  j_append_if_nonempty(pd_Series, banding,bandings)
#  if j_band_to_mask(pd_Series, banding).sum() > 0:
#    bandings.append(banding)
  pd_bandings = pd.DataFrame(bandings,columns=['lb_op','lb_val','ub_op','ub_val','a','b']).iloc[:,:-2]
  pd_bandings['num_levels'] = [pd_Series[mask].nunique() for mask in [j_band_to_mask(pd_Series,banding) for banding in bandings]]
  pd_bandings['size'] = [pd_Series[mask].shape[0]/N for mask in [j_band_to_mask(pd_Series,banding) for banding in bandings]]
  return pd_bandings

def j_band_to_cat_col(pd_Series, bandings):
  '''
  converts pandas series and dataframe of banding rules into a categorical series with labels 
  ALWAYS creates an initial value for NaN, even if empty

  output bandings_ dataframe allows labels to be matched to initial rules more easily
  '''
  bandings_ = bandings
  new_col_arr = np.full_like(pd_Series, fill_value=0)
  labels = ['** missing **']
  int_cats = [0]
  gaps = bandings.ub_val - bandings.lb_val
  smallest_gap = gaps[gaps>0].min()
  if np.isnan(smallest_gap): smallest_gap = +np.Inf
  if smallest_gap == 0:
    smallest_gap = +np.Inf
  other_gaps = pd.Series(bandings.ub_val.iloc[1:].to_numpy() - bandings.ub_val.iloc[:-1].to_numpy())
  other_smallest_gap = other_gaps[other_gaps>0].min()
  if other_smallest_gap == 0:
    other_smallest_gap = +np.Inf
  smallest_gap = min(smallest_gap, other_smallest_gap)
  if smallest_gap == +np.Inf:
    smallest_gap = 1
  num_dps = -np.floor(np.log10(smallest_gap))
  num_dps = int(np.maximum(0,num_dps))
  format = f',.{num_dps:.0f}f'


  for idx,row in bandings_.iterrows():
    mask = j_band_to_mask(pd_Series, tuple(list(row.iloc[:6])))
    label = f'''{row['lb_op']}{row['lb_val']:{format}},{row['ub_val']:{format}}{row['ub_op']}'''
    if row['lb_op'] == '=':
      label = f'''{row['lb_val']:{format}}'''
    labels.append(label)
    int_cats.append(idx+1)
    new_col_arr[mask] = idx+1
  bandings_['label'] = labels[1:]
  bandings_.set_index('label',inplace=True)
  new_Series = pd.Series( pd.Categorical(new_col_arr, categories=int_cats, ordered=True), index=pd_Series.index)
  new_Series = new_Series.cat.rename_categories(labels)
  return new_Series, bandings_, labels

def j_cut_row(pd_Series,num_levels,olb,oub,olb_op,oub_op):
  '''
  this function attempts to split the rows of pd_Series falling within the bounds described by 
  old/oub/etc... {old = old lower bound, old_op = old lower bound operation - ie either ">" or ">="}
  into {num_levels} new levels using quantile split
  For each quantile produced, the bounds are identified and packaged up into rows for the bandings_ dataframe
  '''
  arr_edges = pd_Series.quantile(np.arange(0,(num_levels+0.5),1)/num_levels)
  lb = None
  lb_op = None
  ub = None
  unique_list = []
  pending = None
  bandings = []
  for idx,edge in enumerate(arr_edges):
    if edge == np.NaN:
      unique_list.append(edge)
    if ub is None:
      ub = olb
    else:
      if lb is None:
        lb_op = olb_op
      else:
        lb_op = '('
      lb = ub
      ub = edge
    if ub == lb:
      if pending is not None:
        pending = (lb_x_op,lb_x,')',ub_x,idx,idx==len(arr_edges)-1)
        j_append_if_nonempty(pd_Series,pending,bandings)
        pending = None
      if lb not in unique_list:
        unique_list.append(edge)
        bandings.append(('=', lb, '=', ub, idx, idx==len(arr_edges)-1))
    elif pending is not None:
      j_append_if_nonempty(pd_Series,pending,bandings)
      pending = None

    lb_x = lb
    ub_x = ub
    lb_x_op = lb_op
    ub_x_op = ']'
    if idx == len(arr_edges)-1:
      ub_x = oub
      ub_x_op = oub_op
    if idx > 0 and lb_x != ub_x:
      pending = (lb_x_op,lb_x,ub_x_op,ub_x,idx,idx==len(arr_edges)-1)
  if pending is not None:
    j_append_if_nonempty(pd_Series,pending,bandings)

  pd_bandings = pd.DataFrame(bandings,columns=['lb_op','lb_val','ub_op','ub_val','a','b']).iloc[:,:-2]
  pd_bandings['num_levels'] = [pd_Series[mask].nunique() for mask in [j_band_to_mask(pd_Series,banding) for banding in bandings]]
  return pd_bandings

def j_cut_loop(pd_Series, num_levels, bandings_):
  '''
  bandings_ is a dataframe setting out the banding boundaries so far - initially will be just one band 
  running from min to max (or -inf to +inf)
  This function identifies how many categories each band contains, and then calls jcut_row to split the 
  most diverse bands 
  Process is to step through bandings_ and create a replacement version of bandings_ in the list reformx
  '''
  reformx = []
  for idx,row in bandings_.iterrows():
    num_more = int(row['more']) + 1
    if num_more > 1:
      mask = j_band_to_mask(pd_Series, tuple(list(row)))
      bob = j_cut_row(pd_Series[mask],num_more,row['lb_val'],row['ub_val'],row['lb_op'],row['ub_op'])
      reformx.append(bob)
    else:
      reformx.append(pd.DataFrame(row).T)
  bandings_ = pd.concat(reformx)
  # score up which bands span the most categories and record in the "more" column so that next iteration knows which bands to split
  surplus_levels = np.maximum(0,bandings_['num_levels']-1)
  bands_shortfall = num_levels - len(bandings_)
  if np.sum(surplus_levels) > 0:
    bandings_['more'] = surplus_levels * bands_shortfall / np.sum(surplus_levels)
#    bandings_['more'] = (bandings_['num_levels']-1) * (num_levels - len(bandings_)) / (bandings_['num_levels']-1).sum()
# in row above num_levels was set to 11 is num_levels+1 better??
  else:
    bandings_['more'] = 0
  return bandings_

def j_cut(pd_Series, num_levels, num_loops=3):
  '''
  attempts to cut pd_Series into a number (num_levels) of equal sized blobs
  but where data is lumpy (eg num bedrooms) and quantiles approach gives fewer distinct categories 
  than requested at the first attempt, bands containing multiple categories are iteratively 
  re-banded until num_levels bands are achieved, or num_loops completed if sooner
  '''
  bandings_ = pd.DataFrame([['(',-np.Inf,']',+np.Inf,100,num_levels]],columns=['lb_op','lb_val','ub_op','ub_val','num_levels','more'])
  for n in range(num_loops):
    bandings_ = j_cut_loop(pd_Series, num_levels, bandings_)
    bandings_.reset_index(drop=True,inplace=True)

  return bandings_

def j_band2(pd_Series, num_levels,lump_threshold=0.05 ):
  '''
  first uses j_band1 to fish out lumps bigger than threshold
  this returns bandings dataframe with everything in between the lumps indicated by open ranges
  "size" column is percentage falling into each band

  this function then looks for bandings which are bigger than 1/num_levels and splits them with j_cut2
  '''
  bandings = j_band1(pd_Series,lump_threshold)
  bandings_ = bandings[[x for x in bandings.columns if x != "size"]] 
  bandings_['more'] = bandings['size'] * num_levels
  bandings_ = j_cut_loop(pd_Series, num_levels, bandings_)
  bandings_.reset_index(drop=True,inplace=True)
  bandings_ = j_cut_loop(pd_Series, num_levels, bandings_)
  bandings_.reset_index(drop=True,inplace=True)

  return bandings_

def j_band2_old(pd_Series, num_levels,lump_threshold=0.05 ):
  '''
  first uses j_band1 to fish out lumps bigger than threshold
  this returns bandings dataframe with everything in between the lumps indicated by open ranges
  "size" column is percentage falling into each band

  this function then looks for bandings which are bigger than 1/num_levels and splits them with j_cut2
  '''
  bandings = j_band1(pd_Series,lump_threshold)
 
  reformx = []
  for idx,row in bandings.iterrows():
    num_more = int(row['size'] * num_levels) + 1

    if num_more > 1:
      mask = j_band_to_mask(pd_Series, tuple(list(row)))
      bob = j_cut_row(pd_Series[mask],num_more,row['lb_val'],row['ub_val'],row['lb_op'],row['ub_op'])
      reformx.append(bob)
    else:
      reformx.append(pd.DataFrame(row).T)
  bandings_ = pd.concat(reformx)


  return bandings_.reset_index(drop=True)



# x_factor_col_name = 'upp'    #h_affluence_v2'
# #x_factor_col_name = 'Density'
# weight_field_col_name = WEIGHT_FLD
# amounts_fields_col_names = [RESPONSE_FLD]
# data = dtest[[WEIGHT_FLD, RESPONSE_FLD,x_factor_col_name]].copy()
# pd_Series = data[x_factor_col_name]
# bandings = j_band2(pd_Series,num_levels=20,lump_threshold=.03)
# bandings
# # %%

# x_factor_col_name = 'upp'    #h_affluence_v2'
# #x_factor_col_name = 'Density'
# weight_field_col_name = WEIGHT_FLD
# amounts_fields_col_names = [RESPONSE_FLD]
# data = dtest[[WEIGHT_FLD, RESPONSE_FLD,x_factor_col_name]].copy()
# pd_Series = data[x_factor_col_name]
# bandings = j_cut(pd_Series,20)
# bandings
# # %%

# x_factor_col_name = 'upp'    #h_affluence_v2'
# #x_factor_col_name = 'Density'
# weight_field_col_name = WEIGHT_FLD
# amounts_fields_col_names = [RESPONSE_FLD]
# data = dtest[[WEIGHT_FLD, RESPONSE_FLD,x_factor_col_name]].copy()
# pd_Series = data[x_factor_col_name]
# bandings = j_band1(pd_Series,0.055)
# bandings
# # %%
# new_Series, bandings_, labels = j_band_to_cat_col(pd_Series, bandings)
# binned_x_factor_col_name = 'bob'
# data[binned_x_factor_col_name] = new_Series
# grp_data = j_grouper(data, 
#                   binned_x_factor_col_name, 
#                   weight_field_col_name   , 
#                   amounts_fields_col_names)
# _ = j_plotter(grp_data, 
#                   binned_x_factor_col_name, "x_axis_title", 
#                   weight_field_col_name   , "weight_label",
#                   amounts_fields_col_names, ["amounts_labels"], "amounts_axis_title",
# #                  x_bin_labels = None,
# #                  save_filename=None, save_folder=None, save_bucket = working_bucket,  
# #                  figsize = (10,6), ylim_weight = None, ylim_amounts = None,  
# #                  reduce_xlabel = False, rotation = 0
# )
def find_dec_places(flt):
    decimal_places = -int(f'{flt:e}'.split('e')[-1])
    for d in range(decimal_places,decimal_places+10):
      print(d, round(flt,d) == round(flt,decimal_places+14), round(flt,d) , round(flt,decimal_places+14))

#find_dec_places(1.00 - 1.11 + .000000003)



def standard_plot(data, 
                  binned_x_factor_col_name, x_axis_title, 
                  weight_field_col_name   , weight_label,
                  amounts_fields_col_names, amounts_labels, amounts_axis_title,
                  x_bin_labels = None,
                  save_filename=None, save_folder=None, save_bucket = working_bucket,  
                  figsize = (10,6), ylim_weight = None, ylim_amounts = None,  
                  reduce_xlabel = False, rotation = 0):
#def standard_plot(data, column, savefolder, time = None, map = None,
#        rotation = 0, reduce_xlabel = False, order = None, subset = None, weights = None,
#        figsize = (10,6), palette = ["orange","blue", "green"], ylim = None,
#        bucket = working_bucket, x_title = None):
    """Generates plots to compare actual values vs prediction values

    Args:
        data (DataFrame): dataframe with predictions/actuals as amounts not rates
                                     and weight values (single column)
                                     and pre-binned factor values
        binned_x_factor_col_name (str): column name to use for x axis bins
        amounts_fields_col_names (str): iterable of column names to show as lines 
                                        plot will show weighted average of these amounts using...
        weight_field_col_name (str):    column name to use for weights - will be plotted as bars
                                        and also used in weighted average calculation                               
        save_folder (str): Folder to save plots. 
        save_filename (str): Filename to save plots
        save_bucket (google cloud storage bucket, optional): Bucket for savefolder. Defaults to working_bucket.
        rotation (int, optional): Degrees of rotation for x axis labels. Defaults to 0.
        reduce_xlabel (bool, optional): Removes every other tick label for the x axis. Defaults to False.
        figsize (tuple, optional): Size of figure. Defaults to (10,6).
        ylim_amounts(list, optional): y limit [min, max] for secondary axis (average value). If None, uses default values.
        ylim_weight(list, optional): y limit [min, max] for primary axis (total weight). If None, uses default values.

    Returns:
        group_by dataframe - grouped by bins, shows total weights and w.avg amounts for each bin
    """
    

    grp = data.groupby(binned_x_factor_col_name)[amounts_fields_col_names + [weight_field_col_name]].sum()
    # Get average of weighted predictions by weights per quantile
    for x in amounts_fields_col_names:
        grp[x] = grp[x] / grp[weight_field_col_name]
    
    grp_avg_amounts = grp.loc[:,amounts_fields_col_names].copy()
    grp_avg_amounts.reset_index(inplace = True)
    line_data = grp_avg_amounts.melt(id_vars = binned_x_factor_col_name)
    if x_bin_labels:
        line_data[binned_x_factor_col_name] = np.array(x_bin_labels)[line_data[binned_x_factor_col_name].cat.codes]
    else:
        line_data[binned_x_factor_col_name] = line_data[binned_x_factor_col_name].astype("str")

    # Get total weights for each group
    bar_data = data.groupby(binned_x_factor_col_name)[[weight_field_col_name]].sum()
    bar_data.reset_index(inplace = True)
    if x_bin_labels:
        bar_data[binned_x_factor_col_name] = np.array(x_bin_labels)[bar_data[binned_x_factor_col_name].cat.codes]
    else:
        bar_data[binned_x_factor_col_name] = bar_data[binned_x_factor_col_name].astype(str)

    # Plot
    sns.set_theme(style = "white")
    fig, ax1 = plt.subplots(figsize = figsize)

    ax1 = sns.barplot(x = binned_x_factor_col_name,
                        y = weight_field_col_name,
                        data = bar_data,
                        alpha = 0.3,
                        color = "blue"
                        )
    if reduce_xlabel:
        for label in ax1.xaxis.get_ticklabels()[::2]:
            label.set_visible(False)
            
    ax1.tick_params(axis = "x",
                    rotation = rotation
                )
    # ax1.set_xlabel(xlabel = labels)
    ax1.set_ylabel(weight_label)
    plt.xlabel(x_axis_title)
    linewidth = 2
    if ylim_weight:
        ymin = ylim_weight[0]
        ymax = ylim_weight[1]
        ax1.set_ylim(ymin, ymax)

    ax2 = ax1.twinx()
    ax2 = sns.lineplot(x = binned_x_factor_col_name,
                        y = "value",
                        hue = "variable",
                        data = line_data,
                        linewidth = linewidth,
                        sort = False,
    )
#                        palette = palette)
#    ax2.legend(labels=amounts_labels)
#    ax2.legend()
    L = ax2.legend()
    for a,b in zip(L.get_texts(),amounts_labels):
        a.set_text(b)
    ax2.set_ylabel(amounts_axis_title)
    if ylim_amounts:
        ymin = ylim_amounts[0]
        ymax = ylim_amounts[1]
        ax2.set_ylim(ymin, ymax)

    fig.tight_layout()
    if save_filename:
        blob_path = save_folder + str(save_filename)
        save_img(save_bucket, blob_path)
    
    grp_avg_amounts[weight_field_col_name] = bar_data[weight_field_col_name]

    return grp_avg_amounts


def create_x_labels(bin_edges,format_string='3.1f'):
    '''
    Converts BinEdges (list of numbers) into a list of labels
    shiwing the range in each bin.  
    eg BinEdges of [-inf,1,2,3,inf] will output 
    ['<= 1','1 - 2','2 - 3','> 3']

    Parameters
    ----------
    BinEdges : List of numbers
        Positions of bin edges
    format : String
        DESCRIPTION. The default is '3.1f'.

    Returns
    -------
    xLabels : List of strings
        Labels to be used on x-axis of chart

    '''
    x_labels = []
    for i in range(len(bin_edges)-1):
        if bin_edges[i] == -np.inf:
            x_labels.append(f'<= {bin_edges[i+1]:{format_string}}')
        elif bin_edges[i+1] == np.inf:
            x_labels.append(f'> {bin_edges[i]:{format_string}}')
        else:
            x_labels.append(f'{bin_edges[i]:{format_string}} - {bin_edges[i+1]:{format_string}}')
    return x_labels

def nice_bins(x,
              acceptable_num_bins,
              tails,
              nice_widths=[1,2,5],
              centered=True,
              include_outliers=(True,True)):
    '''
    Calculates a binning strategy based on the distribution of 
    the input field x.  Note bins are by default open at the left, closed
    at the right - ie 1-2 means (1,2] or x < 1 <= 2

    Parameters
    ----------
    x : Panda Series
        Column of values to be used for the binning process
    acceptable_num_bins : tuple of ints
        tuple giving (min,max) number of bins allowed (excludes outliers)
    tails : tuple of floats
        Indicates proportion of data that can be omitted from chart 
        (or but in the "outliers" bin) at either end of the chart 
        Proportion is based on a simple row count
        Expects numbers in range 0-1
    centre_at : None
        Not used
    nice_widths : List of ints
        Numbers considered "nice" for bin widths.  
        Default values of [1,2,5] indicates these values times
        any power of 10 will be considered.  
    weight : None
        Not used
    centered : bool
        Suppose bin width ends up at 2.  If centered = True the actual
        bins will be of the form [1-3,3-5,5-7,7-9].  If false they will
        be of the form [2-4,4-6,6-8], ie "centered" means that the bin 
        centers are at integer multiples of bin width.  
        The default is True.
    include_outliers : bool
        Depending on the Tails settings, not all of the data will fall 
        into the series of bins created.  If an element of includeOutliers 
        is true additional bins will be included at the corresponding 
        end of the scale to show either everything below the bottom 
        or everything above the top of the series of bins.  
        The default is (True,True).

    Returns
    -------
    nice_bins_list,format_string
    nice_bins_list is a simple list of the bin edges (bookended with +/- inf if
        outliers included)
    format_string is the suggested formatting string to use in creating the 
        x-axis labels

    '''

    min_num_bins,max_num_bins = acceptable_num_bins
    pc_tails = [100*x for x in tails]
    beg,end = np.nanpercentile(x,pc_tails)    
    bin_width_at_minimum = (end-beg    ) /(min_num_bins-1)
    bin_width_at_maximum = (end-beg    ) /(max_num_bins-1)
    nw=nice_widths
    nw.append(10)
    log_nice_widths = np.log10(nw) 
    def min_acceptable_bin_width(bw,lw):
        frac_log_bw,int_log_bw = np.modf(100 + np.log10(bw))
        return nw[np.argmax(lw>=frac_log_bw)] * np.power(10,int_log_bw-100)
#        return np.power(10,lw[np.argmax(lw>=fracLogbw)]+intLogbw)
    bw_using_min_num = min_acceptable_bin_width(bin_width_at_minimum,log_nice_widths)        
    bw_using_max_num = min_acceptable_bin_width(bin_width_at_maximum,log_nice_widths)        
    if bw_using_max_num < bw_using_min_num:
        bin_width = bw_using_max_num
        num_bins = max_num_bins
    else:        
        bin_width = bw_using_min_num
        num_bins = min_num_bins
    nBinBeg = int(beg // bin_width)
    bw_multiples = list(range(nBinBeg,nBinBeg+num_bins))
    if centered:
        nBinBeg = int((beg-0.5*bin_width) // bin_width ) 
        bin_width = bin_width * .5
        bw_multiples = list(range(nBinBeg*2+1,nBinBeg*2+1+num_bins*2,2))
    if bin_width.is_integer():
        nice_bins_list = [x * int(bin_width) for x in bw_multiples if (x-1) * int(bin_width) < end]
        format_string = ','
    else:
        Numdps = int(-np.floor(np.log10(bin_width)+.00001))
# line above relies on fact that BinWidths were single digit numbers 1,2,5
# however centering can mean you end up with 2.5 which needs two digits, so...
        if np.round(bin_width,Numdps) != bin_width:
            Numdps += 1            
        format_string = f'.{Numdps}f'
        nice_bins_list = [round(x * bin_width,Numdps) for x in bw_multiples if round((x-1) * bin_width,Numdps) < end]
    if include_outliers[0]:
        nice_bins_list = [-np.inf] + nice_bins_list 
    if include_outliers[1]:
        nice_bins_list =             nice_bins_list + [np.inf]    
    return nice_bins_list,format_string

def nice_bins_wrapper(factor_name, dataset, save_filename_prefix):
    if (dataset[factor_name].dtype != 'O') and (dataset[factor_name].nunique() > 50):
        dataset["prebins"] = dataset[factor_name].astype(float)
        dataset.loc[dataset.prebins==-999,"prebins"] = np.nan  
        nice_bins_list, format_string = nice_bins(x=dataset.prebins,
                acceptable_num_bins=[10,12],
                tails=(.01,.99),
                nice_widths=[1,2,5],
                centered=False,
                include_outliers=(True,True))
        formatted_x_labels = create_x_labels(nice_bins_list,format_string=format_string)
        dataset['bins'] = pd.cut(dataset["prebins"],bins=nice_bins_list)    #,labels=formatted_x_labels)  
        formatted_x_labels = ['NULL'] + formatted_x_labels
        dataset['bins'] = pd.Categorical.from_codes(dataset.bins.cat.codes+1,ordered=True,categories = formatted_x_labels)
    else:
        dataset["bins"] = dataset[factor_name]
        formatted_x_labels = None
    grp = standard_plot(data=dataset, binned_x_factor_col_name = 'bins', x_axis_title = factor_name, 
                  weight_field_col_name = "weight"  , weight_label = "exposure years",
                  amounts_fields_col_names = ['Actual','Mod1_amount'], amounts_labels=['Actual','Model1'],
                  amounts_axis_title='storm capped burn cost',
                  x_bin_labels = formatted_x_labels,
                  ylim_weight = [0,400_000], ylim_amounts=[0,25],
                  save_filename=f'{save_filename_prefix}_{factor_name}', save_folder=f"Plots/Storm/5/{MODEL_XTN}/AvE/", save_bucket = working_bucket,  
                  rotation=90)

def matshow_plot(data1, x1, y1, z1, use_rank1=True,
                 data2=None, x2=None, y2=None, z2=None, 
                 sq_size = 3_000):
    ''' x1 y1 etc are col names'''
    data1["_x"] = (data1[x1]/sq_size).round(0).astype(int)
    data1["_y"] = (data1[y1]/sq_size).round(0).astype(int)
    dfg = data1.groupby(["_x","_y"])[z1].mean()
    df = dfg.reset_index(drop=False)
    if use_rank1:
      df[z1] = df[z1].rank()
    nrows, ncols = df['_x'].max() + 1, df['_y'].max() + 1
    img1 = np.full((nrows, ncols), np.nan)
    ind = df['_x']*ncols + df['_y']
    np.put(img1, ind, df[z1])
    fig, (ax1, ax2) = plt.subplots(1,2)
    ax1.matshow(img.T, cmap='magma'), ax1.invert_yaxis()
    ax2.matshow(img2.T, cmap='magma'), ax2.invert_yaxis(), ax2.legend()
    return

##############################################################################
# one ways    
# grouper wrapper returns binned data using a variety of binning strategies
# one_way_plot uses grouper_wrapper to bin data and then plots with j_plotter
##############################################################################
def grouper_wrapper(factor_name, dataset, values_list, 
                      split_by=None,
                      num_bins_roughly = 10, 
                      no_bin_limit = 30, 
                      lump_threshold_pct = None,
                      nice_bins_flag=False, 
                      nice_bins_tails=(.01,.999), 
                      nice_bins_nice_widths=[1,2,5], 
                      nice_bins_centered=False, 
                      nice_bins_include_outliers=(True,True), 
                      save_filename=None, 
                      save_folder=f"Plots/Temp/", 
                      save_bucket = working_bucket,  
):
    # treatment of numeric fields needing banding (up to 30 considered ok as is)
    if (dataset[factor_name].dtype != 'O') and (dataset[factor_name].nunique() > no_bin_limit):
        dataset["prebins"] = dataset[factor_name].astype(float)
        dataset.loc[dataset.prebins==-999,"prebins"] = np.nan  
        # option 1 is nice bins
        if nice_bins_flag:  
            nice_bins_list, format_string = nice_bins(x=dataset.prebins,
                acceptable_num_bins=[num_bins_roughly,int(num_bins_roughly*1.3)],
                tails=nice_bins_tails,
                nice_widths=nice_bins_nice_widths,
                centered=nice_bins_centered,
                include_outliers=nice_bins_include_outliers)
            formatted_x_labels = create_x_labels(nice_bins_list,format_string=format_string)
            dataset['bins'] = pd.cut(dataset["prebins"],bins=nice_bins_list)    #,labels=formatted_x_labels)  
            formatted_x_labels = ['NULL'] + formatted_x_labels
            dataset['bins'] = pd.Categorical.from_codes(dataset.bins.cat.codes+1,ordered=True,categories = formatted_x_labels)
        # option 2 is the j_band approach
        else:
            if lump_threshold_pct: lump_threshold = lump_threshold_pct
            else: lump_threshold = .5/num_bins_roughly
            bandings = j_band2(dataset["prebins"],num_levels=num_bins_roughly,lump_threshold=lump_threshold)
            new_Series, bandings_, labels = j_band_to_cat_col(dataset["prebins"], bandings)
            dataset["bins"] = new_Series
            formatted_x_labels = None
    # anything else - no banding 
    else:
        dataset["bins"] = dataset[factor_name].astype("category")
        formatted_x_labels = ['NULL'] + list(dataset.bins.cat.categories.astype(str))
        dataset['bins'] = pd.Categorical.from_codes(dataset.bins.cat.codes+1,ordered=True,categories = formatted_x_labels)
    if split_by is None: grp = dataset.groupby(["bins"],dropna=False)[values_list].sum()
    else: grp = dataset.groupby(["bins",split_by],dropna=False)[values_list].sum()
    # returns grouped data in a form the plotter function likes
    return grp, formatted_x_labels

def one_way_plot(df, df_for_gg, col_to_plot_name, weight_field_col_name, amounts_fields_col_names,
                 split_by=None,
                 amounts_labels=None,
                 y2_axis_label="avg",
                 num_bins_roughly=8, 
                 scale_to=None,
                 **kwargs):
    # split out the binning kwargs from the plotter ones
    bin_kwargs = {k:v for k,v in kwargs.items() if k[:10] == 'nice_bins_'}
    plot_kwargs = {k:v for k,v in kwargs.items() if k[:8] == 'plotter_' }
    other_kwargs = {k:v for k,v in kwargs.items() if k[:8] != 'plotter_' and k[:10] != 'nice_bins_'}
    # df is the full data set - will be used to extract x-axis values
    # df_for_gg is all the y-values to be plotted (x value will be added in the function)
    df_for_gg['x'] = df[col_to_plot_name]
    gg,formatted_x_labels = grouper_wrapper("x",df_for_gg,values_list=[weight_field_col_name]+amounts_fields_col_names,
                                            split_by=split_by,
                                            num_bins_roughly=num_bins_roughly,**bin_kwargs)
#    gz = gg.unstack("accept").unstack("cover").fillna(0).reset_index()
    gz = gg.fillna(0).reset_index()
    if formatted_x_labels is None:
        gz['labels'] = gz.bins
    else:
        gz['labels'] = formatted_x_labels
    gz['col_name'] = col_to_plot_name
    # Get average of weighted predictions by weights per quantile

    for x in amounts_fields_col_names:
        gz[x] = gz[x] / gz[weight_field_col_name]
        if scale_to:
            scaler = df_for_gg[scale_to].sum() / df_for_gg[x].sum()
            gz[x] = gz[x] * scaler
    if gz.labels.dtype != object: gz.labels = gz.labels.fillna(-np.inf)
    gz.set_index('labels',inplace=True)
    if not amounts_labels:
       amounts_labels = amounts_fields_col_names
    j_plotter(gz, 
                      'labels', col_to_plot_name, 
                      weight_field_col_name   , weight_field_col_name,
                      amounts_fields_col_names, amounts_labels, y2_axis_label,
                      x_bin_labels = None,
                      **plot_kwargs,**other_kwargs,
                      )

def date_to_float(x):
  try:  
    if pd.isna(x):
        return np.nan
    return ((x.year) + ((x.month-1) / 12.) + ((x.day-1) / 372.) )
  except:
    print(x)
    return np.nan
  

def create_bandings_df(df_full, mod_facs, num_bins_roughly=10,lump_threshold=2,nunique_ok=20,silent=True,
                       eliminate_inf=True):
    '''
    yuck yuck, cases:
    a) it's a date field (datetime probs won't work) - convert to string and thence to 2022.25 type float
    b) it's floatable - convert to float
    then (a or b): use banding algorithm to create list of breakpoints effectively
    some faff around the edges to try to remove infinity (where it remains, next stage should skip)
    c) above fails and:
    ci) it's not a string: put individual amounts in the bandings df with = as the operator
    cii) it is a string: put individual amounts in a special string value column with a flag 
                (otherwise parquet can't save it)
    '''
    outl = []
    for factor_name in mod_facs:
        if not silent:  print(factor_name)

        dataset = df_full[[factor_name]].copy()
        try:
            if "datetime.date" in str(type(dataset[factor_name].iloc[0])):
                dataset["prebins"] = dataset[factor_name].apply(date_to_float)
            else:
                dataset["prebins"] = dataset[factor_name].astype(float)
            dataset.loc[dataset.prebins==-999,"prebins"] = np.nan
            num_bins_roughly=num_bins_roughly
            #use spf function to create a bandings dataframe, then add an extra row for null (null will have to be tested first!)
            bandings = j_band2(dataset["prebins"],num_levels=num_bins_roughly,lump_threshold=lump_threshold)
            bandings['median'] = np.nan
            copy_first_row=bandings.iloc[0:1].copy()
            copy_first_row['null'] = 'y'
            bandings = pd.concat([copy_first_row, bandings],axis=0)

            for idx,row in bandings.iterrows():
                mask = j_band_to_mask(dataset["prebins"], tuple(list(row.values)[:6]))
                median = dataset[mask]["prebins"].median()
                bandings.loc[idx,'median'] = median
                if eliminate_inf:
                  if row.lb_val == -np.inf:
                      if median != row.ub_val:
                          bandings.loc[idx,"lb_val"] = median
                      else:
                          bandings.loc[idx,"lb_val"] = dataset[mask]["prebins"].min()
                  if row.ub_val == np.inf:
                      if median != row.lb_val:
                          bandings.loc[idx,"ub_val"] = median
                      else:
                          bandings.loc[idx,"lb_val"] = dataset[mask]["prebins"].min()
            bandings['col_name'] = factor_name
            outl.append(bandings)
        except:
    #        if (dataset[factor_name].dtype != 'O') and (dataset[factor_name].nunique() > 30):
            if (dataset[factor_name].nunique() <= nunique_ok):
                if (dataset[factor_name].dtype != 'O'):
                    bandings = pd.DataFrame(dataset[factor_name].unique(),columns=['lb_val'])
                    bandings['col_name'] = factor_name
                    bandings['lb_op'] = "="
                    outl.append(bandings)
        #            grp = dataset.groupby(["bins"])[values_list].sum()
                else:
                    bandings = pd.DataFrame(dataset[factor_name].unique(),columns=['str_val'])
                    bandings['col_name'] = factor_name
                    bandings['str_match'] = "y"
                    outl.append(bandings)
        #            grp = dataset.groupby(["bins"])[values_list].sum()
            else:
                print("skipping ",factor_name)
    do = pd.concat(outl,axis=0)
    if "null" not in do.columns: do["null"] = None
    if "str_match" not in do.columns: do["str_match"] = None
    return do


'''
Calc GINI / LR
'''

def calc_GINI_coeff(df_w, df_actual, df_pred, return_array=False):
  '''
  df_pred used for ordering so is a RATE
  df_actual is an AMOUNT
  '''
  df = pd.DataFrame(index=df_w.index)
  df['weight'] = df_w
  df['actual'] = df_actual
  df['pred'] = df_pred
  df = df.sort_values('pred')

  def cumsum(pmf):
    cdf = np.empty(len(pmf) + 1, dtype='float32')
    cdf[0] = 0
    np.cumsum(pmf, out=cdf[1:])
    return cdf

  cumX = cumsum(df['weight'].to_numpy())
  cumY = cumsum(df['actual'].to_numpy())
  cumX = cumX / cumX[-1]
  cumY = cumY / cumY[-1]
  if return_array:
    return cumX, cumY
  return 2 * (0.5 - np.trapz(cumY,cumX))

def GINI_plot(df, weight_colname, target_colname, pred_list, step_size = .01, plot_diag=False):

  x_range = np.arange(.0,1.00001,step_size)
  gini_chart_df = pd.DataFrame(x_range,columns=['x'])
  for col in pred_list:
      cumX, cumY = calc_GINI_coeff(df[weight_colname], df[target_colname], df[col], return_array=True)
      gini_chart_df[col] =  [cumY[np.searchsorted(cumX, p, side="left")] for p in x_range]
  if plot_diag:
      gini_chart_df["diag"] =  [p for p in x_range]
  gini_chart_df.set_index("x",inplace=True)
  gini_chart_df.plot() 
  

