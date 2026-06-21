import matplotlib.pyplot as plt

def plot_pnl_distribution(pnl, var):
    plt.hist(pnl, bins=50)
    plt.axvline(var, color='red')
    plt.show()