import numpy as np

dim = 2
level = 20

level_to_nodes = 1

weight = lambda x: 1.0

weights = [lambda x: 1.0 for _ in range(dim)]
left_bounds = np.array([0 for _ in range(dim)])
right_bounds = np.array([1 for _ in range(dim)])

# TODO: below, map_rv only treats dim=2; need to process also higher dimensions!

# first param
left_a = -0.2
right_a = 1.0

# second
left_b = -0.4
right_b = 1.2

# function to map points from [0, 1] to an interval [left, right]
map_rv = lambda left, right, x: left + (right - left) * x
