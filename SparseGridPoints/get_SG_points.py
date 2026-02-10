from sg_lib.grid.grid import *
from sg_lib.algebraic.multiindex import *

from config.config import *
    
if __name__ == '__main__':
	
	Grid_obj 				= Grid(dim, level, level_to_nodes, left_bounds, right_bounds, weights)	
	Multiindex_obj 			= Multiindex(dim)

	multiindex_set = Multiindex_obj.get_std_total_degree_mindex(level)

	sg_points = Grid_obj.get_std_sg_surplus_points(multiindex_set)

	print('no points for dim =', dim, 'and level =', level, ' is n =', sg_points.shape[0])
	print('**********************')
	print('**********************')

	mapped_a     = map_rv(left_a, right_a, sg_points[:, 0])
	mapped_b     = map_rv(left_b, right_b, sg_points[:, 1])

	for i, grid_point in enumerate(sg_points):
		print('original point: ({}, {})'.format(grid_point[0], grid_point[1]))
		print('mapped point: ({}, {})'.format(mapped_a[i], mapped_b[i]))
		print('**********************')
	