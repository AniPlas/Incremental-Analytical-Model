"""
L 21/05/2024
This file extract the parameters from the Excel file.
This allows to use the Excel file as a GUI.

The parameters include, the bi-crystal parameters, the loading parameters, the resolution of the data.

This pyhon is inspired from python code and this video:
https://www.youtube.com/watch?v=pGifqVvF9qs
"""

import pandas as pd
import numpy as np
from BiCrystal import Bicrystal
import time
from TestData import TestParameters, TestMeta, TestData

start_global = time.time()

# Extraction of the parameters in the Excel file
start = time.time()
path_excelGUI = r"GUI_incremental_analytical_model.xlsm"
l_parameters = list()
_data_bicrystal = np.array(pd.read_excel(path_excelGUI, sheet_name="Bicrystal", header=None), dtype=float)
_path_to_parameters = np.array(pd.read_excel(path_excelGUI, sheet_name="Path", header=None), dtype=str)
_data_test = np.array(pd.read_excel(path_excelGUI, sheet_name="Test", header=None))
_data_label = np.array(pd.read_excel(path_excelGUI, sheet_name="Label", header=None), dtype=str)
print(f"Duree lecture excel : {time.time()-start}")
l_path_param = [_path_to_parameters[0][0],None, _path_to_parameters[1][0],None]
Param = TestParameters(*[i[~np.isnan(i)] for i in _data_bicrystal[:-1]],_data_bicrystal[-1][0],*[i for i in l_path_param],
                       *[i[~np.isnan(i)] for i in _data_test],euler_angles_sequence = "ZXZ")

print(Param)
# Definition of the bicrystal
bicrystal = Bicrystal(Param.euler_angles_1, Param.euler_angles_2,
                      Param.elasticity_tensor_1,Param.elasticity_tensor_2,
                      Param.inelastic_parameters_1, Param.inelastic_parameters_2,
                      Param.volume_fraction_1)
Meta=TestMeta()
label = _data_label[0][0]
destination_directory = _data_label[1][0]
Meta.set_label(label if not label == 0 else None)

# Launch test
start = time.time()
Returned_values = bicrystal.start_test(*Param.imposed_strain_rate,Param.loading_axis, *Param.time_step, *Param.max_iterations, l_plastic_strain_snapshot= [0.002,0.01,0.02])
print(f"Test duration : {time.time() - start}s")
Meta.calculate_time()
# Creating the TestData object to save the results.
global_test_data = TestData(Meta,Param,Returned_values)
start = time.time()

global_test_data.save(destination_directory)
print(f"Save duration: {time.time() - start}s")

print(f"Total duration : {time.time() - start_global}")

print(Meta)
