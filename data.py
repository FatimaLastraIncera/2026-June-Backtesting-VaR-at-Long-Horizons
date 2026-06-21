import numpy as np
import pandas as pd

from data.data_loader import get_sp500_daily_values, return_generators

class FinancialData:
    def __init__(self) -> None:
        self.values = None
        self.returns = None
        self.logreturns = None
        
        
    def load(self, values=None, returns=None, logreturns=None):
        if values is not None:
            self.values = values
            
        if returns is not None:
            self.returns = returns
    
        if logreturns is not None:
            logreturns.logreturns = logreturns
            
            
            
class RealData(FinancialData):
    def __init__(self, start_date, end_date) -> None:
    
        values = get_sp500_daily_values(start_date, end_date)
        simple_returns = values.pct_change().dropna()
        log_returns = np.log(values / values.shift(1)).dropna()
        dates = values.index

        self.values = np.array(values)
        self.returns = np.array(simple_returns)
        self.logreturns = np.array(log_returns)
        self.dates = np.array(dates)
        
        
class SimulatedData(FinancialData):
    def __init__(self, n, type='gaussian', baseline=100, seed=None, **kwargs) -> None:

        if type not in return_generators:
            raise ValueError(f"Type of returns {type} not supported for SimulatedData")

        log_returns = return_generators[type](
            n,
            seed=seed,
            **kwargs
        )

        simple_returns = np.exp(log_returns) - 1
        values = baseline * np.exp(np.cumsum(log_returns))

        self.values = np.array(values)
        self.returns = np.array(simple_returns)
        self.logreturns = np.array(log_returns)
        
        
class MultiAssetData(FinancialData):
    pass


