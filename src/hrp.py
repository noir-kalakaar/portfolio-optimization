import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

def get_ivp(cov):
    """Compute the inverse-variance portfolio"""
    ivp = 1. / np.diag(cov)
    ivp /= ivp.sum()
    return ivp

def get_cluster_var(cov, c_items):
    """Compute variance per cluster"""
    cov_slice = cov.iloc[c_items, c_items]
    w_ = get_ivp(cov_slice).reshape(-1, 1)
    c_var = np.dot(np.dot(w_.T, cov_slice), w_)[0, 0]
    return c_var

def get_quasi_diag(link):
    """Sort clustered items by distance"""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = link[-1, 3]
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df1 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df1])
        sort_ix = sort_ix.sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()

def get_rec_bipart(cov, sort_ix):
    """Compute HRP alloc"""
    w = pd.Series(1.0, index=sort_ix)
    c_items = [sort_ix]
    while len(c_items) > 0:
        c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        for i in range(0, len(c_items), 2):
            c_items0 = c_items[i]
            c_items1 = c_items[i + 1]
            c_var0 = get_cluster_var(cov, c_items0)
            c_var1 = get_cluster_var(cov, c_items1)
            alpha = 1 - c_var0 / (c_var0 + c_var1)
            w[c_items0] *= alpha
            w[c_items1] *= 1 - alpha
    return w

def hrp_portfolio(returns):
    """
    Calculates the Hierarchical Risk Parity portfolio.
    """
    cov = returns.cov()
    corr = returns.corr()
    
    # Distance matrix
    dist = np.sqrt(0.5 * np.clip(1 - corr, 0, 2))
    # Replace nans with 0
    dist = dist.fillna(0)
    
    # Perform linkage
    link = linkage(squareform(dist), method='single')
    sort_ix = get_quasi_diag(link)
    
    # Get indexer array
    sort_ix_array = corr.columns.get_indexer(corr.columns[sort_ix])
    
    # Compute weights
    weights = get_rec_bipart(cov, sort_ix_array.tolist())
    weights.index = corr.columns[sort_ix]
    
    return weights.sort_index()
