"""PFC controllers that drive the HPC.

handset   hand-set controllers (no training): the commands a perfect controller would send and
          an ideal readout, giving the ceiling before a trained RNN takes their place
          (they drive hpcpfc_lab.interface.HPCLoop).
bridge    the HPC (numpy, fixed) as an environment stepped by a torch PFC, many placements of an
          item vocabulary per batch.
rnn       the trained PFC: a GRU / vanilla RNN with a low-rank readback and linear velocity and
          answer readouts.
"""
