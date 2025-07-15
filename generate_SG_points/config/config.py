import numpy as np

dim 	= 2
level 	= 5

level_to_nodes = 1

weight = lambda x: 1.0

weights 		= [lambda x: 1. for d in range(dim)]
left_bounds    	= np.array([0 for d in range(dim)])
right_bounds   	= np.array([1 for d in range(dim)])

# first param
left_a  = 0.2
right_a = 1.2

# second
left_b   = -2.0
right_b  = 2.0

# function to map points from [0, 1] to an interval [left, right]
map_rv = lambda left, right, x: left + (right - left)*x