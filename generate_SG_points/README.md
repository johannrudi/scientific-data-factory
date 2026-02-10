# Generator for Sparse Grid Points

## 2D

### Set up points generation

Edit the file `config/config.py`.

```python
dim = 2
level = 123  # values 1 .. 200 give 1 ... 20100 points

# ...

left_a = -0.2
right_a = 1.0

left_b = -0.4
right_b = 1.2
```

| level | n_points |
| -----:| --------:|
| 14    | 105      |
| 22    | 253      |
| 32    | 496      |
| 45    | 1035     |
| 63    | 2016     |
| 89    | 4005     |
| 126   | 8001     |
| 179   | 16110    |
| 200   | 20100    |

### Run points generation

```sh
python3 get_SG_points_2d.py
```
