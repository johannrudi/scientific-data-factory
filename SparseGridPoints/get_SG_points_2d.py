import pathlib

import numpy as np
from config.config import *
from sg_lib.algebraic.multiindex import *
from sg_lib.grid.grid import *

SHOW_MAPPED_POINTS = False


if __name__ == "__main__":
    assert 2 == dim

    # setup data structures
    Grid_obj = Grid(dim, level, level_to_nodes, left_bounds, right_bounds, weights)
    Multiindex_obj = Multiindex(dim)

    # generate points
    multiindex_set = Multiindex_obj.get_std_total_degree_mindex(level)
    sg_points = Grid_obj.get_std_sg_surplus_points(multiindex_set)

    print(f"Number of points for {dim=}, {level=}: n={sg_points.shape[0]}")

    # map points
    mapped_a = map_rv(left_a, right_a, sg_points[:, 0])
    mapped_b = map_rv(left_b, right_b, sg_points[:, 1])

    # set directory
    outputDir = pathlib.Path("./generated_data")

    # set filename
    n_points = len(mapped_a)
    filename = f"sg_2d_l{level}_n{n_points}.npy"

    # save points as numpy file
    mapped_points = np.empty((n_points, 2), dtype=np.float32)
    for i, (a, b) in enumerate(zip(mapped_a, mapped_b)):
        mapped_points[i, 0] = a
        mapped_points[i, 1] = b

    print(f"{mapped_points.shape=}, {mapped_points.dtype=}")
    print(f"{outputDir=}")
    print(f"{filename=}")
    np.save(outputDir / filename, mapped_points, allow_pickle=False)

    if not SHOW_MAPPED_POINTS:
        exit()

    # print points
    print(f"Map points: original -> new [{left_a}, {right_a}] x [{left_b}, {right_b}]")
    for i, grid_point in enumerate(sg_points):
        print(f"{i}\t{grid_point[0]}, {grid_point[1]} -> {mapped_a[i]}, {mapped_b[i]}")
