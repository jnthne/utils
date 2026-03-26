import pandas as pd
import numpy as np
from random import sample

import datetime
import yaml 

import sys
sys.path.append(r'C:\PythonProjects\VSC\Investments\code')
# import utils.standard_plot_functions as spf
# import utils.momentum_data_functions as mdf
# import b_data_build_fns as dbf
import utils.model_functions as umf

pred_thresholds_df = pd.DataFrame(
    dict(pctile=[1,3,5,25],
         rank=[1,3,5,150],
         tgt=[3,2,1,0],
         acc=[3,3,2,1],
         )
)

class portfolio():
    def __init__(self,fn_get_prices
                 ,trail_adj=0.002
                 ,aggregate_transactions=False
                 ,default_amount=10_000
                 ,pred_thresholds_df=pd.DataFrame()
                 ,macro_params = {}
                #  ,max_hold_time=datetime.timedelta(minutes=30)
                #  ,daily_close_at=datetime.time(15, 59)
                #  ,close_all_date=None
                 ):
        '''
        transactions_dict = {trans_ID: ticker, datetime, etc....}
        live_holdings_transactions_dict = {TransID: {ticker, datetime, avg_price, etc....} }
        plus
        live_holdings_transactions_by_ticker_dict  {ticker:[transid list]}
        '''
        self.prices = fn_get_prices
        self.trail_adj = trail_adj
        self.trans_ID = 0
        self.aggregate_transactions = aggregate_transactions
        self.default_amount = default_amount
        self.pred_thresholds_df = pred_thresholds_df.sort_values("rank",ascending=False)
        self.macro_params = macro_params

        self.transactions_dict = {}
        self.live_holdings_transactions_dict = {}
        self.live_holdings_transID_list_by_ticker_dict = {}
        self.endofday_dict = {}
        self.daily_transactions_list = []

    def load_transactions_file(self, filename, create_endof_day_daily=True):
        trans_df_in = pd.read_parquet(filename)
        self.transactions_dict = trans_df_in.to_dict(orient="index")
        self.trans_ID = 0
        # self.trans_ID = list(trans_df_in.index)[-1]
        # now need to work through all transactions to recreate live_holdings data
        # now update the live holdings dicts!
        # if trans_type[:4] == "open":
        '''
        cases:  could be open where no previous position held
                or open where previous position exists and transId to remain separate
                or close where previous position exists and transId should be given
                or open where need to aggregate with existing transids
                or close where need to aggregate with existing transids
        difficult to know which when you've just got num units involved!
        why does it matter?
        - if aggregate: always maintain one transaction and stick together - easy
        - if not: if no trans for ticker: open
                  if there are:
                     if same direction: open new one
                     ow: try to match up trans with existing one to close - ok if closed previous 100%, o/w impossible
        '''
        prev_endofday = None
        for transID_orig, transaction_dict in self.transactions_dict.items():
            ticker = transaction_dict['ticker']
            trans_type = transaction_dict['trans_type']
            trans_ID_to_close = transaction_dict['trans_ID']
            if not np.isnan(trans_ID_to_close): trans_ID_to_close = int(trans_ID_to_close)
            change_in_units = transaction_dict['change_in_units']
            curr_price = transaction_dict['price']
            curr_datetime = transaction_dict['datetime']
            if create_endof_day_daily:
                print(transaction_dict)
                endofday_datetime = curr_datetime
                if prev_endofday:
                    if prev_endofday.date() < endofday_datetime.date():
                        print("running eod")
                        self.endofday_calcs(curr_datetime=prev_endofday)
                prev_endofday = endofday_datetime

            self.daily_transactions_list.append(transaction_dict)

            live_holdings_transID_list = []
            if ticker in self.live_holdings_transID_list_by_ticker_dict.keys():
                live_holdings_transID_list = self.live_holdings_transID_list_by_ticker_dict[ticker]
            existing_holdings = len(live_holdings_transID_list) > 0
            if ((existing_holdings and self.aggregate_transactions) or
                (trans_type[:4] == "clos")):   # no aggregating needed, ow would have hit previous if block
                if (existing_holdings and self.aggregate_transactions):
                    existing_holdings_transID = live_holdings_transID_list[0] # there will be only one
                    existing_holdings_transaction = self.live_holdings_transactions_dict[existing_holdings_transID]
                else:      
                    existing_holdings_transID = trans_ID_to_close                  # must have been specified
                    existing_holdings_transaction = self.live_holdings_transactions_dict[existing_holdings_transID]

                existing_avg_price = existing_holdings_transaction['avg_price']
                existing_units_held = existing_holdings_transaction['units_held']
                new_units_held = existing_units_held + change_in_units
                if abs(new_units_held) < 1e-8: new_units_held = 0
                if new_units_held == 0: #tidy up
                    self.live_holdings_transactions_dict.pop(existing_holdings_transID)
                    live_holdings_transID_list.remove(existing_holdings_transID)
                    if len(live_holdings_transID_list) == 0:
                        self.live_holdings_transID_list_by_ticker_dict.pop(ticker)
                else:
                    '''
                    more cases:  expand position - change_in_units same sign as existing => update avg price
                                close position  - change_in_units opp sign, but new units same sign or 0 => avg price remains same
                                position reversed! - new units opp sign!! => avg price is now the new price!
                    '''
                    if np.sign(existing_units_held) * np.sign(new_units_held) == -1:        #reversal
                        new_avg_price = curr_price
                    elif np.sign(existing_units_held) * np.sign(change_in_units) == -1:     #close
                        new_avg_price = existing_avg_price
                    else:                                                                   #aggregate
                        new_avg_price = ((existing_units_held * existing_avg_price + change_in_units * curr_price) / 
                                        (existing_units_held + change_in_units )) 
                    existing_holdings_transaction['avg_price'] = new_avg_price
                    existing_holdings_transaction['units_held'] = new_units_held

            elif trans_type[:4] == "open":   # no aggregating needed, ow would have hit previous if block
                self.live_holdings_transactions_dict[self.trans_ID] = dict(
                        ticker=ticker, datetime=curr_datetime, avg_price=curr_price, 
                        units_held = change_in_units,
                        )
                live_holdings_transID_list.append(self.trans_ID)
                self.live_holdings_transID_list_by_ticker_dict[ticker] = live_holdings_transID_list
            else:                             # close without aggregating - just adjust specified transID
                print("unexpected outcome in perform action")

            self.trans_ID += 1


    def perform_action(self, curr_datetime, ticker, trans_type, amount=None, trans_ID=None, proportion=1.):
        ''' trans type can be close, open_long or open_short '''
        assert trans_type in (['close','open_long','open_short'])
        curr_price = self.prices(ticker,curr_datetime)
        if trans_type[:4] == "open":
            if trans_type == "open_long": direction = +1
            else:                         direction = -1
            if not amount: amount = self.default_amount
            change_in_units=amount/curr_price*direction
        else:
            if self.aggregate_transactions:
                trans_ID = self.live_holdings_transID_list_by_ticker_dict[ticker][0] # list of one transaction
            transaction_to_close = self.live_holdings_transactions_dict[trans_ID]
            # {TransID: {ticker, datetime, avg_price, etc....} }
            opening_price = transaction_to_close["avg_price"]
            change_in_units=-transaction_to_close["units_held"]*proportion

        change_in_cash = -change_in_units * curr_price
        # transactions_dict = {trans_ID: ticker, datetime, etc....}
        trans_dict = dict(
                    ticker=ticker, datetime=curr_datetime, price=curr_price, 
                    change_in_units = change_in_units,
                    change_in_cash = change_in_cash,
                     trans_type = trans_type, 
                     trans_ID=trans_ID,
                    # closing_transaction = closing_transaction, 
                    # gain_loss = gain_loss,
                    )
        self.transactions_dict[self.trans_ID] = trans_dict
        self.daily_transactions_list.append(trans_dict)
        # now update the live holdings dicts!
        # if trans_type[:4] == "open":
        '''
        cases:  could be open where no previous position held
                or open where previous position exists and transId to remain separate
                or close where previous position exists and transId should be given
                or open where need to aggregate with existing transids
                or close where need to aggregate with existing transids
        '''
        live_holdings_transID_list = []
        if ticker in self.live_holdings_transID_list_by_ticker_dict.keys():
            live_holdings_transID_list = self.live_holdings_transID_list_by_ticker_dict[ticker]
        existing_holdings = len(live_holdings_transID_list) > 0
        if ((existing_holdings and self.aggregate_transactions) or
            (trans_type[:4] == "clos")):   # no aggregating needed, ow would have hit previous if block
            if (existing_holdings and self.aggregate_transactions):
                existing_holdings_transID = live_holdings_transID_list[0] # there will be only one
                existing_holdings_transaction = self.live_holdings_transactions_dict[existing_holdings_transID]
            else:      
                existing_holdings_transID = trans_ID                                                    # must have been specified
                existing_holdings_transaction = self.live_holdings_transactions_dict[existing_holdings_transID]

            existing_avg_price = existing_holdings_transaction['avg_price']
            existing_units_held = existing_holdings_transaction['units_held']
            new_units_held = existing_units_held + change_in_units
            if abs(new_units_held) < 1e-8: new_units_held = 0
            if new_units_held == 0: #tidy up
                self.live_holdings_transactions_dict.pop(existing_holdings_transID)
                live_holdings_transID_list.remove(existing_holdings_transID)
                if len(live_holdings_transID_list) == 0:
                    self.live_holdings_transID_list_by_ticker_dict.pop(ticker)
            else:
                '''
                more cases:  expand position - change_in_units same sign as existing => update avg price
                            close position  - change_in_units opp sign, but new units same sign or 0 => avg price remains same
                            position reversed! - new units opp sign!! => avg price is now the new price!
                '''
                if np.sign(existing_units_held) * np.sign(new_units_held) == -1:        #reversal
                    new_avg_price = curr_price
                elif np.sign(existing_units_held) * np.sign(change_in_units) == -1:     #close
                    new_avg_price = existing_avg_price
                else:                                                                   #aggregate
                    new_avg_price = ((existing_units_held * existing_avg_price + change_in_units * curr_price) / 
                                    (existing_units_held + change_in_units )) 
                existing_holdings_transaction['avg_price'] = new_avg_price
                existing_holdings_transaction['units_held'] = new_units_held

        elif trans_type[:4] == "open":   # no aggregating needed, ow would have hit previous if block
            self.live_holdings_transactions_dict[self.trans_ID] = dict(
                    ticker=ticker, datetime=curr_datetime, avg_price=curr_price, 
                    units_held = change_in_units,
                    )
            live_holdings_transID_list.append(self.trans_ID)
            self.live_holdings_transID_list_by_ticker_dict[ticker] = live_holdings_transID_list
        else:                             # close without aggregating - just adjust specified transID
            print("unexpected outcome in perform action")

        self.trans_ID += 1
        return

    # def get_stops_list(self, holdings_dict, curr_datetime, **kwargs):
    def get_stops_list(self, curr_datetime, ticker):
        stops_list=[]

        if ticker in self.live_holdings_transID_list_by_ticker_dict.keys():
            curr_price = self.prices(ticker,curr_datetime)
            live_holdings_transID_list = self.live_holdings_transID_list_by_ticker_dict[ticker]
            for trans_ID in live_holdings_transID_list:
                transaction = self.live_holdings_transactions_dict[trans_ID]
                stop = False
                if "stop_price" in transaction.keys():
                    curr_stop = transaction['stop_price']

                    curr_long = transaction['units_held'] > 0
                    if curr_long:
                        if curr_price < curr_stop: stop = True
                        transaction['stop_price'] = np.maximum(curr_price * (1-self.trail_adj), curr_stop)

                    curr_short = transaction['units_held'] < 0
                    if curr_short:
                        if curr_price > curr_stop: stop = True
                        transaction['stop_price'] = np.minimum(curr_price * (1+self.trail_adj), curr_stop)
                if "stop_datetime" in transaction.keys():
                    if curr_datetime >= transaction['stop_datetime']: stop=True
                if stop: stops_list.append(trans_ID)
        return stops_list

    def preds_to_actions(self, curr_datetime, preds_df_in, verbose=False):
        # preds_df to be ticker & pctile (percentile rank over n days) only
        # low pctile => buy
        preds_df = preds_df_in[['ticker','pctile']].sort_values('pctile',ascending=True).copy()
        num_rows =preds_df.shape[0]
        preds_df['long_rank'] = range(num_rows)
        preds_df['short_rank'] = range(num_rows)[::-1]

        ocl_list = []
        ocs_list = []
        action_list = []
        curr_long_count = 0
        curr_short_count = 0
        rol_count = 0
        ros_count = 0
        rcl_count = 0
        rcs_count = 0
        ocl_count = 0
        ocs_count = 0
        for idx, row in preds_df.iterrows():
            ticker = row.ticker
            pctile = row.pctile
            if pctile < 50: 
                check_long = True
                rank  = row.long_rank
            else:
                check_long = False
                rank = row.short_rank
                pctile = 100 - pctile

            stops_list = self.get_stops_list(curr_datetime, ticker)
            num_stops = len(stops_list)

            tgt, acc = 0,0
            for tdx, trow in self.pred_thresholds_df.iterrows():
                if rank < trow['rank'] and pctile < trow['pctile']: 
                    tgt, acc = trow['tgt'], trow['acc']
                else:
                    break
            if not check_long: tgt, acc = -tgt, -acc

            live_holdings_transID_list = []
            if ticker in self.live_holdings_transID_list_by_ticker_dict.keys():
                live_holdings_transID_list = self.live_holdings_transID_list_by_ticker_dict[ticker]
            h = len(live_holdings_transID_list)
            if h > 0:
                any_old_transaction = self.live_holdings_transactions_dict[live_holdings_transID_list[0]]
                if any_old_transaction['units_held'] < 0: h = -h
                if h > 0: curr_long_count += h
                if h < 0: curr_short_count -= h

            # now tgt, acc and h are all signed correctly (-ve for short)

            # if verbose: 
            #     if tgt + acc == 0 and h == 0:
            #         pass
            #     else:
            #         print(ticker, pctile, check_long, tgt, acc, h)

            # deal with longs
            if h>=0 and h<tgt: 		
                action_list.append( (ticker, "open_long", []))
                rol_count += 1
            if h>0 and h>tgt:										
                if num_stops > 0:
                    n = min(num_stops, h-tgt)
                    action_list.append( (ticker, "close", stops_list[:n]))
                    rcl_count += n
                else:	
                    if h>acc:	
                        action_list.append( (ticker, "close", live_holdings_transID_list[:1]))
                        if verbose: print("must close: ",(ticker, "close", live_holdings_transID_list[:1]))
                        rcl_count += 1
                    else:	
                        ocl_list.append(dict(ticker=ticker,trans_ID=live_holdings_transID_list[:1],pctile=pctile))
                        if verbose: print("may close: ",dict(ticker=ticker,trans_ID=live_holdings_transID_list[:1],pctile=pctile))
                        ocl_count += 1
            # flip for shorts
            if h<=0 and h>tgt: 		
                action_list.append( (ticker, "open_short", []))
                ros_count += 1
            if h<0 and h<tgt:	
                if num_stops > 0:
                    n = min(num_stops, tgt-h)
                    action_list.append( (ticker, "close", stops_list[:n]))
                    rcs_count += n
                else:	
                    if h<acc:	
                        action_list.append( (ticker, "close", live_holdings_transID_list[:1]))
                        rcs_count += 1
                    else:	
                        ocs_list.append(dict(ticker=ticker,trans_ID=live_holdings_transID_list[:1],pctile=pctile))
                        ocs_count += 1

        num_ocl_to_action = 0
        if "max_long_count" in self.macro_params.keys():
            max_long_count = self.macro_params["max_long_count"]
            new_long_count = curr_long_count + rol_count - rcl_count
            if new_long_count > max_long_count:
                num_ocl_to_action = min(ocl_count, new_long_count - max_long_count, )
            new_long_count = curr_long_count + rol_count - rcl_count - num_ocl_to_action
        num_ocs_to_action = 0
        if "max_short_count" in self.macro_params.keys():
            max_short_count = self.macro_params["max_short_count"]
            new_short_count = curr_short_count + ros_count - rcs_count
            if new_short_count > max_short_count:
                num_ocs_to_action = min(ocs_count, new_short_count - max_short_count, )
            new_short_count = curr_short_count + ros_count - rcs_count - num_ocs_to_action
        if "max_imbalance" in self.macro_params.keys():
            max_imbalance = self.macro_params["max_imbalance"]
            if new_long_count - new_short_count - max_imbalance > 0:
                num_ocl_to_action = min(ocl_count, num_ocl_to_action + new_long_count - new_short_count - max_imbalance , )
            if new_short_count - new_long_count - max_imbalance > 0:
                num_ocs_to_action = min(ocs_count, num_ocs_to_action + new_short_count - new_long_count - max_imbalance , )

        if num_ocl_to_action > 0:
            if verbose: print("ocl", ocl_list)
            ocl_df = pd.DataFrame(ocl_list).sort_values("pctile")
            for idx, row in ocl_df[:num_ocl_to_action].iterrows():
                action_list.append( (row['ticker'], "close", row['trans_ID']))

        if num_ocs_to_action > 0:
            if verbose: print("ocs", ocs_list)
            ocs_df = pd.DataFrame(ocs_list).sort_values("pctile")
            for idx, row in ocs_df[:num_ocs_to_action].iterrows():
                action_list.append( (row['ticker'], "close", row['trans_ID']))

        return action_list

    def action_action_list(self, curr_datetime, action_list, proportion=1.):
        for action in action_list:
            ticker = action[0]
            trans_type = action[1]
            trans_ID_list = action[2]
            if len(trans_ID_list) == 0:   # opens
                self.perform_action(curr_datetime, ticker, trans_type)  #, amount=None, trans_ID=None, proportion=1.)
            else:                         # closes
                for trans_ID in action[2]:
                    self.perform_action(curr_datetime, ticker, trans_type, trans_ID=trans_ID, proportion=proportion)

    def sell_all(self, curr_datetime):
        action_list = []
        for ticker, trans_ID_list in self.live_holdings_transID_list_by_ticker_dict.items():
            trans_type = 'close'
            action_list.append((ticker, trans_type, trans_ID_list))
            # for trans_ID in trans_ID_list:
            #     self.perform_action(curr_datetime, ticker, trans_type, trans_ID=trans_ID, proportion=proportion)
        self.action_action_list(curr_datetime, action_list, proportion=1.)

    # def get_stops_list(self, holdings_dict, curr_datetime, **kwargs):
    def get_close_all_action_list(self):
        action_list=[]

        for ticker, live_holdings_transID_list in self.live_holdings_transID_list_by_ticker_dict.items():
            for trans_ID in live_holdings_transID_list:
                action_list.append( (ticker, "close", [trans_ID]))
        return action_list

    def holdings_at(self, curr_datetime):
        trans_df = pd.DataFrame(self.transactions_dict).T
        trans_df = trans_df.loc[trans_df['datetime'] <= curr_datetime]
        holdings = trans_df.groupby("ticker")["change_in_units"].sum().to_dict()
        holdings['cash'] = trans_df["change_in_cash"].sum()
        return holdings
    # def holdings_of(self, ticker, curr_datetime=None):
    #     holdings=self.holdings
    #     if curr_datetime: holdings = self.holdings_at(curr_datetime)
    #     if ticker in holdings.keys(): return holdings[ticker]
    #     return 0
    def portfolio_value(self, curr_datetime=None,verbose=False):
        # holdings=self.holdings
        # if curr_datetime: holdings = self.holdings_at(curr_datetime)
        holdings = self.holdings_at(curr_datetime)
        value=holdings.pop("cash")
        long, short = 0, 0
        for ticker, units in holdings.items():
            curr_price = self.prices(ticker,curr_datetime)
            if verbose: print(ticker, curr_price, units)
            curr_value = units*curr_price
            value+= curr_value
            if units > 0: long  += curr_value
            else:         short -= curr_value
        return value, long, short

    def endofday_calcs(self, curr_datetime):
        # self.endofday_dict = {}    # {datetime: {ticker: price	value	rt units	rt cash	rt gl	day gl} }
        # for everything in yesterday's endofday dict, create new rec for today
        list_of_yesterdays = list(self.endofday_dict.keys())
        endof_today = {}
        self.endofday_dict[curr_datetime] = endof_today
        yesterdays_rt_gls = {}
        if len(list_of_yesterdays)>0:
            yesterday = list_of_yesterdays[-1]
            endof_yesterday = self.endofday_dict[yesterday]
            for ticker in endof_yesterday.keys():
                ticker_endof_yesterday = endof_yesterday[ticker]
                # print(f"copy across {ticker}")
                yesterdays_rt_gls[ticker] = ticker_endof_yesterday['rt_gl']
                price = self.prices(ticker,curr_datetime)
                ticker_endof_today = dict(
                    price=price,
                    rt_units=ticker_endof_yesterday['rt_units'],
                    rt_cash=ticker_endof_yesterday['rt_cash'],
                )
                ticker_endof_today['value'] = ticker_endof_today['rt_units'] * price
                ticker_endof_today['rt_gl'] = ticker_endof_today['rt_cash'] + ticker_endof_today['value']
                ticker_endof_today['day_gl'] = ticker_endof_today['rt_gl'] - ticker_endof_yesterday['rt_gl']
                endof_today[ticker] = ticker_endof_today
        for trans_dict in self.daily_transactions_list:
            ticker = trans_dict['ticker']
            if ticker in endof_today.keys():  # combine transaction with existing endof_today entry
                # print(f"combine {ticker}")
                # print(trans_dict)
                ticker_endof_today = endof_today[ticker]
                ticker_endof_today['rt_units'] = ticker_endof_today['rt_units'] + trans_dict['change_in_units']
                ticker_endof_today['rt_cash'] = ticker_endof_today['rt_cash'] + trans_dict['change_in_cash']
                ticker_endof_today['value'] = ticker_endof_today['rt_units'] * ticker_endof_today['price']
                ticker_endof_today['rt_gl'] = ticker_endof_today['rt_cash'] + ticker_endof_today['value']
                yesterdays_rt_gl = 0
                if ticker in yesterdays_rt_gls.keys(): yesterdays_rt_gl = yesterdays_rt_gls[ticker] 
                ticker_endof_today['day_gl'] = ticker_endof_today['rt_gl'] - yesterdays_rt_gl
            else:                             # create endof_today entry
                # print(f"create {ticker}")
                # print(trans_dict)
                price = self.prices(ticker,curr_datetime)
                ticker_endof_today = dict(
                    price=price,
                    rt_units=trans_dict['change_in_units'],
                    rt_cash=trans_dict['change_in_cash'],
                )
                ticker_endof_today['value'] = ticker_endof_today['rt_units'] * price
                ticker_endof_today['rt_gl'] = ticker_endof_today['rt_cash'] + ticker_endof_today['value']
                ticker_endof_today['day_gl'] = ticker_endof_today['rt_gl']
                endof_today[ticker] = ticker_endof_today #add to endof_today dict

        self.daily_transactions_list = []
        return
    