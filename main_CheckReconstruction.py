"""

CHECK IF THE DATASET IS RECONSTRUCTABLE BY GETTING ONE SAMPLE FROM .h5
AND COMPARING WITH THE ORIGINAL SIMULATION DATA.

"""

import dataset_utils
import os
import pyvista as pv
import torch
from   scipy.ndimage import distance_transform_edt
    
# LOAD DATA FROM DATASET
raw_shape       = (256, 256, 256)

#dataset_path        = "Train_Deepore_256_256_256_dataset.h5"
#simulation_path     = "/home/gabriel/remote/hal/dissertacao/simulations/Train_Deepore_256_256_256/DeePore_Samples/DeePore_Sample_00000/vis152000/"
#sample_idx          = 0

dataset_path        = "Train_Deepore_256_256_256_dataset.h5"
simulation_path     = "/home/gabriel/remote/hal/dissertacao/simulations/Train_Deepore_256_256_256/DeePore_Samples/DeePore_Sample_00000/vis152000/"
sample_idx          = 0

# LOAD DATASET DATA (one sample)
#vel_z_rec, vel_y_rec, vel_x_rec, edt_rec = dataset_utils.get_sample(dataset_path, sample_idx)
# LOAD DATASET DATA (one sample after reading the batch)
vel_z_rec, vel_y_rec, vel_x_rec, edt_rec = dataset_utils.get_batch(dataset_path, 
                                                                   sample_indices=[sample_idx,sample_idx+1,sample_idx+2,sample_idx+3,sample_idx+4], 
                                                                   device='cpu')

print(vel_z_rec.size(), vel_y_rec.size(), vel_x_rec.size(), edt_rec.size())
vel_z_rec, vel_y_rec, vel_x_rec, edt_rec = vel_z_rec[0], vel_y_rec[0], vel_x_rec[0], edt_rec[0]

# LOAD SIMULATION DATA
summary_path    = os.path.join(simulation_path, "summary.pvti")
mesh            = pv.read(summary_path)
vel_x_orig      = mesh["Velocity_x"].reshape(raw_shape, order="F")
vel_y_orig      = mesh["Velocity_y"].reshape(raw_shape, order="F")
vel_z_orig      = mesh["Velocity_z"].reshape(raw_shape, order="F")
sign_dist_orig  = mesh["SignDist"].reshape(raw_shape, order="F")
sign_dist_orig  = distance_transform_edt(sign_dist_orig>0)

# CONVERT ALL DATA TO TENSOR FORMAT (to be comparable)
vel_x_orig      = torch.as_tensor(vel_x_orig, dtype=torch.float16)
vel_y_orig      = torch.as_tensor(vel_y_orig, dtype=torch.float16)
vel_z_orig      = torch.as_tensor(vel_z_orig, dtype=torch.float16)
sign_dist_orig  = torch.as_tensor(sign_dist_orig, dtype=torch.float16)


# VERIFY IF TENSOR IS THE SAME
is_same            = torch.equal(edt_rec, sign_dist_orig)
print("Means z: ", vel_z_orig.mean(), vel_z_rec.mean())
print("Means y: ", vel_y_orig.mean(), vel_y_rec.mean())
print("Means x: ", vel_x_orig.mean(), vel_x_rec.mean())
print("Arrays the same: ", is_same)





# SAVE TO VISUALIZE IN PARAVIEW
"""
def write_pvti_from_arrays(
    vel_z: np.ndarray,
    vel_y: np.ndarray,
    vel_x: np.ndarray,
    edt:   np.ndarray,
    filename: str = "output.pvti",
    spacing=(1.0, 1.0, 1.0),
    origin=(0.0, 0.0, 0.0),
):

    # --- 1) Sanity checks ---
    if not (vel_x.shape == vel_y.shape == vel_z.shape == edt.shape):
        raise ValueError("All arrays must have the same shape (D, H, W).")

    D, H, W = vel_x.shape  # assuming (z, y, x)

    # --- 2) Create a UniformGrid (VTK ImageData) ---
    grid = pv.ImageData()
    # VTK uses (nx, ny, nz) = (W, H, D)
    grid.dimensions = (W, H, D)
    grid.spacing    = spacing  # voxel size
    grid.origin     = origin   # origin

    # --- 3) Attach arrays as point data ---
    # VTK / PyVista expect data flattened in Fortran order (z, y, x).
    grid["Velocity_x"] = vel_x.ravel(order="F")
    grid["Velocity_y"] = vel_y.ravel(order="F")
    grid["Velocity_z"] = vel_z.ravel(order="F")
    grid["SignDist"]   = edt.ravel(order="F")

    # --- 4) Save with .pvti extension ---
    # PyVista chooses the correct VTK XML writer based on extension.
    grid.save(filename)
    print(f"Saved {filename} with fields: Velocity_x, Velocity_y, Velocity_z, SignDist")
    
    
    
write_pvti_from_arrays(vel_z_rec.numpy().astype(np.float32),
                       vel_y_rec.numpy().astype(np.float32),
                       vel_x_rec.numpy().astype(np.float32), 
                       edt_rec.numpy().astype(np.float32),
                       "example_rec_float16.vti")

write_pvti_from_arrays(vel_z_orig.numpy().astype(np.float32),
                       vel_y_orig.numpy().astype(np.float32),
                       vel_x_orig.numpy().astype(np.float32),
                       sign_dist_orig.numpy().astype(np.float32),
                       "example_orig_float16.vti")
"""
