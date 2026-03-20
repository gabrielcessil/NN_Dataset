import numpy as np
import torch
import math
from pathlib import Path
from typing import Tuple, Union
from scipy.ndimage import distance_transform_edt
import re
import utils

# ==============================================================================
# RESTART WRITER (MATCHES ScaLBL_ColorModel::Initialize)
# ==============================================================================

def write_start_raw(
    filename: str,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    pr: np.ndarray,
):
    """
    Writes Start.00000.raw as a DENSE 3D buffer.
    Input arrays must be (Nz, Ny, Nx) including Halos.
    Layout: [Ux(0,0,0), Uy(0,0,0), Uz(0,0,0), Pr(0,0,0), Ux(0,0,1)...]
    """
    Nz, Ny, Nx = ux.shape
    N = Nz * Ny * Nx
    
    print(f"   -> Writing DENSE start file: {Nx}x{Ny}x{Nz} ({N} voxels)")

    # 1. Stack into (Nz, Ny, Nx, 3)
    # We don't need the 'Boolean' flag because C++ Map(i,j,k) tells us if it's fluid.
    dense_grid = np.stack((ux, uy, uz, pr), axis=-1) # Shape: (Z, Y, X, 4)

    # 2. Flatten and Ensure float64
    # C-Order flattening ensures (Z, Y, X) order
    buffer = dense_grid.astype(np.float64) 

    # 3. Write to file
    with open(filename+".raw", "wb") as f:
        buffer.tofile(f)

    print(f"   -> Written {filename} ({buffer.nbytes / 1024**2:.2f} MB)")

def write_domain_raw(path: str, x_sample: np.ndarray, filename: str = "domain.raw") -> str:
    """
    x_sample: 3D (Nz, Ny, Nx), 0 = solid, 1 = fluid (uint8)
    """
    p = Path(path) if path else Path(".")
    p.mkdir(parents=True, exist_ok=True)
    out_path = p / filename
    np.asarray(x_sample, dtype=np.uint8).tofile(out_path)
    print(f"   -> domain.raw written to: {out_path}")
    return str(out_path)

# ==============================================================================
# AUXILIARY: DOMAIN, FORCE, TIMESTEP, DB
# ==============================================================================

def write_domain_raw(path: str, x_sample: np.ndarray, filename: str = "domain.raw") -> str:
    """
    x_sample: 3D (Nz, Ny, Nx), 0 = solid, 1 = fluid (uint8)
    """
    p = Path(path) if path else Path(".")
    p.mkdir(parents=True, exist_ok=True)
    out_path = p / filename
    np.asarray(x_sample, dtype=np.uint8).tofile(out_path)
    print(f"   -> domain.raw written to: {out_path}")
    return str(out_path)


def order_ceil(value: float) -> float:
    if value <= 0:
        return 0.0
    log_value = math.log10(value)
    exponent  = math.ceil(log_value)
    return 10 ** exponent


def timestep_calculation(
    matriz_binaria: np.ndarray,
    tau: Union[float, int],
    Re: float = 0.01,
    Dens: float = 1.0,
    safety_factor: float = 10.0,
) -> int:
    L = np.max(matriz_binaria.shape)
    T = int(safety_factor * 3 * L**2 * Dens / (Re * (tau - 0.5)))
    return int(order_ceil(T))


def force_calculation(
    matriz_binaria: np.ndarray,
    tau: Union[float, int],
    Re: float = 0.01,
    Dens: float = 1.0,
) -> float:
    dist_transform = distance_transform_edt(matriz_binaria)
    if dist_transform.size == 0 or np.max(dist_transform) == 0:
        return 0.0
    R    = float(np.max(dist_transform))
    Visc = (tau - 0.5) / 3.0
    Fx   = (Re * 8.0 * (Visc**2)) / (Dens * (R**3))
    return Fx

def pressure_calculation(
    matriz_binaria: np.ndarray,
    tau:        Union[float, int],
    Re:         float = 0.01,
    Dens:       float = 1.0,
    )->float:
    
    L               = matriz_binaria.shape[0]
    dist_transform  = distance_transform_edt(matriz_binaria)
    if dist_transform.size == 0 or np.max(dist_transform) == 0: return 0.0
    R               = np.max(dist_transform)
    Visc            = (tau - 0.5) / 3.0
    dP              = (Re * 8.0 * (Visc ** 2) * L) / (Dens * (R ** 3))

    return dP

def write_lbpm_db(
    path: str,
    *,
    db_name:    str = "simulation.db",   # used if `path` is a directory
    bc:         int = 0,
    din:        float = 1.0,
    dout:       float = 1.0,
    fz:         float = 0.0,
    fx:         float = 0.0,
    fy:         float = 0.0,
    tau:        float = 1.5,
    timestep_max: int = 100000000,
    tolerance: float = 1e-6,
    Start: bool = True,
    # Domain
    domain_filename:str = "domain.raw",
    read_type:      str = "8bit",
    nproc:          Tuple[int, int, int] = (1, 1, 4),
    n:              Tuple[int, int, int] = (256, 256, 128),
    N:              Tuple[int, int, int] = (256, 256, 512),
    offset:         Tuple[int, int, int] = (0, 0, 0),
    voxel_length:   float = 1.0,
    read_values:    Tuple[int, int] = (0, 1),
    write_values:   Tuple[int, int] = (0, 1),
    inlet_layers:   Tuple[int, int, int] = (0, 0, 0),
    outlet_layers:  Tuple[int, int, int] = (0, 0, 0),
    # Visualization
    write_silo:     bool = True,
    save_8bit_raw:  bool = True,
    save_phase_field: bool = True,
    save_pressure:  bool = True,
    save_velocity:  bool = True,
    # Analysis
    analysis_interval:          int = 1000,
    subphase_analysis_interval: int = 5000,
    n_threads:                  int = 0,
    visualization_interval:     int = 5000,
    restart_interval:           int = 100_000_000,
    restart_file:               str = "Restart",
    out_format:                 str = "vtk"
) -> str:
    def tsv3(v): return f"{v[0]}, {v[1]}, {v[2]}"
    def tsv2(v): return f"{v[0]}, {v[1]}"
    def b(v):    return "true" if v else "false"
    def ffmt(x): return f"{x:.6g}"

    text = f"""MRT {{
   tau         = {ffmt(tau)}
   din         = {din}   // inlet density (controls pressure)
   dout        = {dout}  // outlet density (controls pressure)
   F           = {ffmt(fx)}, {ffmt(fy)}, {ffmt(fz)}   // Fx, Fy, Fz
   timestepMax = {timestep_max}
   tolerance   = {ffmt(tolerance)}
   Start       = {b(Start)}
}}
Domain {{
   Filename = "{domain_filename}"
   ReadType = "{read_type}"      // data type

   nproc = {tsv3(nproc)}
   n     = {tsv3(n)}
   N     = {tsv3(N)}

   offset         = {tsv3(offset)} // offset to read sub-domain
   voxel_length   = {ffmt(voxel_length)}     // voxel length (in microns)
   ReadValues     = {tsv2(read_values)}    // labels within the original image
   WriteValues    = {tsv2(write_values)}    // associated labels to be used by LBPM (0:solid, 1..N:fluids)
   BC             = {bc}       // boundary condition type (0 for periodic)
   InletLayers    = {tsv3(inlet_layers)}   // specify layers along the inlet
   OutletLayers   = {tsv3(outlet_layers)}  // specify layers along the outlet
}}
Visualization {{
   format            = "{out_format}"
   write_silo        = {b(write_silo)}     // SILO databases with assigned variables
   save_8bit_raw     = {b(save_8bit_raw)}  // labeled 8-bit binary files with phase assignments
   save_phase_field  = {b(save_phase_field)}  // phase field within SILO database
   save_pressure     = {b(save_pressure)}    // pressure field within SILO database
   save_velocity     = {b(save_velocity)}    // velocity field within SILO database
}}
Analysis {{
   analysis_interval             = {analysis_interval}        // logging interval for timelog.csv
   subphase_analysis_interval    = {subphase_analysis_interval}  // logging interval for subphase.csv
   N_threads                     = {n_threads}                // number of analysis threads (GPU version only)
   visualization_interval        = {visualization_interval}   // interval to write visualization files
   restart_interval              = {restart_interval}         // interval to write restart file
   restart_file                  = "{restart_file}"           // base name of restart file
}}
"""
    p = Path(path)
    # If `path` is a directory or lacks a suffix, write inside it
    if p.suffix == "" or p.is_dir():
        p.mkdir(parents=True, exist_ok=True)
        p = p / db_name
    else:
        p.parent.mkdir(parents=True, exist_ok=True)

    p.write_text(text, encoding="utf-8")
    return text

# ==============================================================================
# MAIN: CREATE .db
# ==============================================================================

include_walls   = True
pressure_driven = True

folder_paths = [
    #"./Test_Oliveira_Parker_120_120_120",
    #"./Test_Oliveira_Leopard_120_120_120",
    #"./Test_Oliveira_Kirby_120_120_120",
    #"./Test_Oliveira_CastleGate_120_120_120",
    #"./Test_Oliveira_Brown_120_120_120",
    #"./Test_Oliveira_BereaUpperGray_120_120_120",
    #"./Test_Oliveira_BereaSinterGray_120_120_120",
    #"./Test_Oliveira_BereaBuff_120_120_120",
    #"./Test_Oliveira_Berea_120_120_120",
    #"./Test_Oliveira_Bentheimer_120_120_120",
    #"./Test_Oliveira_Bandera_120_120_120",
    "./Test_CylinGrain_120_120_120",
    "./Test_CylinPore_120_120_120",
    "./Test_SphGrain_120_120_120",
    "./Test_SphPore_120_120_120",
    ]
sample_pattern = r"Sample_(\d+)$"

# Flow Conditions
tau             = 1.5
Re              = 0.1
Dens            = 1.0

# LBPM Setup
output_format   = "vtk" # One of 'silo' or 'vtk' (cluster)
samples_per_job =  10    # Simulations per job
cpu             =  2    # Total cores
gpu             =  12   # Total RAM 
gres            = "gpu:k40m" # Cluster's partition

# Finds subfolder
pattern = re.compile(sample_pattern) 
for mp in folder_paths:
    
    # Look for SubFolders
    paths = []
    sample_indices = set()

    base_dir = Path(mp)
    if not base_dir.exists():
        print(f"Directory {mp} not found, skipping...")
        continue        
    for sub_dir in base_dir.rglob("Sample_*"):
        if sub_dir.is_dir():
            match = pattern.search(sub_dir.name)
            if match:
                # Keep the exact trailing slash format for your loops
                paths.append(str(sub_dir) + "/")
                sample_indices.add(int(match.group(1)))
                
                
                
    # Make Subfolders Runners
    for path in paths:
        data         = np.fromfile(path+"domain.raw", dtype=np.uint8)
        x_sample     = data.reshape((120, 120, 120))
        
        if include_walls:
            x_sample[  :,  0,  :]=0
            x_sample[  :, -1,  :]=0
            x_sample[  :,  :,  0]=0
            x_sample[  :,  :, -1]=0
            
        Nz, Ny, Nx = x_sample.shape
        if pressure_driven:
            p_drop       = pressure_calculation(x_sample, tau=tau, Re=Re, Dens=Dens)
            write_lbpm_db(
                db_name = path+"start_pressure.db",
                path    = "",
                tau     = tau,
                bc      = 3,
                din     = 1.0+3*p_drop,
                dout    = 1.0,
                nproc   = (1, 1, 1),
                n       = (Nx, Ny, Nz),
                N       = (Nx, Ny, Nz),
                analysis_interval = 1000,
                tolerance         = 1e-6,
                out_format        = output_format,
                Start             = True  
            )
        else:
            force_z      = force_calculation   (x_sample, tau=tau, Re=Re, Dens=Dens)
            write_lbpm_db(
                db_name = path+"start_force.db",
                path    = "",
                tau     = tau,
                bc      = 5,
                fz      = force_z,
                nproc   = (1, 1, 1),
                n       = (Nx, Ny, Nz),
                N       = (Nx, Ny, Nz),
                analysis_interval = 1000,
                tolerance         = 1e-6,
                out_format        = output_format,
                Start             = True  
            )
        
        # Rewrite domain (to include walls)
        write_domain_raw(path, x_sample, filename = "domain.raw")
        
    print(sample_indices)
    # Create slurm runners
    if sample_indices:
        utils.generate_slurm_run_scripts_chunks(
            list(sample_indices),
            n_proc=1,
            gres=gres,
            output_root=f"{mp}/",
            samples_per_job=samples_per_job,
            cpu=cpu, 
            gpu=gpu,
            dispatcher_name=f"Run.sh",
            lbpm_version="lbpm/gpu/omp_dev_fdb757"
            )
            
                

   
        