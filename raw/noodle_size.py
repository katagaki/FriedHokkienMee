"""Use the same cooked diameter for the contact solver and rendered curves."""
import numpy as np
YELLOW_RADIUS=.00137
if __name__=='__main__':
 data=dict(np.load('sim_cache.npz'))
 data['rad'][data['kind']==0]=YELLOW_RADIUS
 np.savez('sim_cache.npz',**data)
