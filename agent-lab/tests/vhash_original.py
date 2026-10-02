"""Reference copies of Vector-HaSH functions, used only by the tests.

Source: https://github.com/FieteLab/VectorHaSH, commit c71317dbf4dfb207c7a6cb061d2c6a776a380e55.
License: MIT, Copyright (c) 2025 FieteLab.

Function bodies are copied verbatim (comments trimmed) from the files named
above each function, so the re-implementation in hpcpfc_lab.hpc can be compared
with the original on identical inputs. Do not edit the bodies.
"""

import numpy as np


# --- src/assoc_utils_np.py ---------------------------------------------------

def relu(x, thresh=0):
    return x * (x > thresh)


def nonlin(x, thresh=2.5):
    return relu(x-thresh, 0)


def gen_gbook(lambdas, Ng, Npos):
    ginds = list(np.cumsum(lambdas))
    ginds = [0] + ginds[:-1]
    gbook=np.zeros((Ng,Npos))
    for x in range(Npos):
        phis = np.mod(x,lambdas)
        gbook[phis+ginds,x]=1
    return gbook


def train_gcpc(pbook, gbook, Npatts):
    return (1/Npatts)*np.einsum('ij, klj -> kil', gbook[:,:Npatts], pbook[:,:,:Npatts])


def pseudotrain_Wsp(sbook, ca1book, Npatts):
    ca1inv = np.linalg.pinv(ca1book[:, :, :Npatts])
    return np.einsum('ij, kjl -> kil', sbook[:,:Npatts], ca1inv[:,:Npatts,:])


def pseudotrain_Wps(ca1book, sbook, Npatts):
    sbookinv = np.linalg.pinv(sbook[:, :Npatts])
    return np.einsum('ij, kli -> klj', sbookinv[:Npatts,:], ca1book[:,:,:Npatts])


def gridCAN_2d(gs,lambdas):
    nruns,Ng,Npatts = gs.shape
    ls = [l**2 for l in lambdas]
    i=0
    gout = np.zeros(gs.shape)
    for j in ls:
        gmod=gs[:,i:i+j,:]
        maxes = gmod.argmax(axis=1)
        for ru in range(nruns):
            gout[ru][maxes[ru]+i,np.arange(Npatts)] = 1
        i=i+j
    return gout


def gcpc_vectorized(pinit, ptrue, Niter, Wgp, Wpg, gbook, lambdas, Np, thresh):
    p = np.copy(pinit)
    for i in range(Niter):
        gin = Wgp@p
        g = gridCAN_2d(gin,lambdas)
        p = nonlin(Wpg@g, thresh)
    return np.linalg.norm(p-ptrue, axis=(1))/Np


# --- src/assoc_utils_np_2D.py ------------------------------------------------

def gen_gbook_2d(lambdas, Ng, Npos):
    gbook = np.zeros((Ng, Npos, Npos))
    for x in range(Npos):
        for y in range(Npos):
            index = 0
            for period in lambdas:
                phi1, phi2 = x % period, y % period
                gpattern = np.zeros((period, period))
                gpattern[phi1, phi2] = 1
                gpattern = gpattern.flatten()
                gbook[index:index+len(gpattern), x, y] = gpattern
                index += len(gpattern)
    return gbook


def shift_matrix(size, shift_amount):
    mat = np.eye(size)
    if shift_amount > 0:
        mat = np.concatenate([mat[-shift_amount:], mat[:size-shift_amount]], axis=0)
    else:
        shift_amount = -shift_amount
        mat = np.concatenate([mat[shift_amount:], mat[:shift_amount]], axis=0)
    return mat


def module_Wgg_axis1(period, shift_amount):
    n = period**2
    W = np.zeros((n, n))
    for i in range(period):
        W[i*period:(i+1)*period,
         i*period:(i+1)*period] = shift_matrix(period, shift_amount)
    return W


def path_integration_Wgg_2d(lambdas, Ng, axis, direction):
    Wgg = np.zeros((Ng, Ng))
    idx = 0
    for period in lambdas:
        n = period**2
        if axis == 1:
            mat = module_Wgg_axis1(period, direction)
        else:
            mat = shift_matrix(n, direction*period)
        Wgg[idx:idx+n, idx:idx+n] = mat
        idx += n
    assert idx == Ng
    return Wgg


# --- src/senstranspose_utils.py ----------------------------------------------

def dynamics_gs_vectorized_patts(sinit,Niter, sbook, pbook, gbook, Wgp, Wpg,Wsp,Wps,lambdas,sparsity,thresh,Npatts):
    Ns = sbook.shape[0]
    Np = pbook.shape[1]
    Ng = gbook.shape[0]
    pin = nonlin(Wps@sinit[:,:,:Npatts], thresh=0)
    p = np.copy(pin)
    for i in range(Niter):
        gin = Wgp@p
        g = gridCAN_2d(gin,lambdas)
        p = nonlin(Wpg@g, thresh)
    pout = np.copy(p)
    gout = np.copy(g)
    sout = np.sign(Wsp@p)
    strue=sbook[:,:Npatts]
    ptrue=pbook[:,:,:Npatts]
    gtrue=gbook[:,:Npatts]
    s_l1_err = np.average(abs(sout - strue))/2
    s_l2_err = np.linalg.norm(sout-strue,axis=(1,2))/(Ns)
    p_l2_err = np.linalg.norm(pout-ptrue,axis=(1,2))/(Np)
    g_l2_err = np.linalg.norm(sout-strue,axis=(1,2))/(Ng)
    struenormed=(strue/np.linalg.norm(strue,axis=0));
    soutnormed=np.einsum('ijk,ik->ijk',sout,1/np.linalg.norm(sout,axis=1));
    dots = np.einsum('ijk,jk->ik',soutnormed,struenormed)
    errpc = p_l2_err
    errgc = g_l2_err
    errsens = s_l2_err
    errsenscup = np.nan*np.zeros_like(errsens)
    errsensl1 = s_l1_err
    return errpc, errgc, errsens, errsenscup, errsensl1
