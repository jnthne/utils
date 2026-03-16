import sys
sys.path.append('C:\PythonProjects\VSC\Investments\code')
import utils.standard_plot_functions as spf
#%%
full_data = zd_train
y_values = ['y','y_avg1','y_avg5','y_avg20']
# temp_data_for_plot = full_data[[x_value] + y_values].copy()
temp_data_for_plot = full_data[y_values].copy()
temp_data_for_plot['one'] = 1
mel = resl.coln[1:40:3]
mel = resl.sort_values("var",ascending=False).iloc[:10]['coln']
for x_value in mel:
    spf.one_way_plot(full_data,temp_data_for_plot,x_value,'one',y_values,num_bins_roughly=20,
                    #scale_to="uncapped",
                    nice_bins_flag=True, nice_bins_tails=(.01,.999),nice_bins_centered=False,
                    plotter_palette=['red','green','blue','grey'],
                    plotter_markers=['o',',',',',','],
                    plotter_dashes=[(2,2),(),(),()],
                    save_filename=None,save_folder=None,save_bucket=None,
                    figsize = (10,6), ylim_weight = None, ylim_amounts = [-.05,.05],
                    reduce_xlabel = False, rotation=90
                    )
