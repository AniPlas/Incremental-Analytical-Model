# Incremental-Analytical-Model
The code present here allows to estimate the mechanical response of bi-crystals to homogeneous far-field loading. The model is based on analytical homogenization formulas for anisotropic elasticity coupled with a viscoplatic constitutive law.

# Run the code

To run the code open the "GUI_incremental_analytical_model.xlsm" file. Enter the information necessary to define the bi-crystal:
1. The two euler angles in "ZXZ" convention
2. The elastic constants for the cubic symmetry
3. The path to the file that define the inelastic parameters used in the viscoplastic constitutive model. A default parameter file is already in the data\MC_parameters directory, the values are taken from (Tsekpuia et al., 2023). For a description of the constants see (Méric, Poubanne and Cailletaud, 1991).
4. Crystal's 1 volume fraction

Then enter the test parameters :
1. Imposed strain rate
2. The loading axis
3. The time step between each increments
4. Maximum number of iteration

Finally a file label can be entered as well as the path to the destination directory.

To run the code press the "RUN" button if macros are enabled, otherwise run the "Interface_excel.py" script after saving the excel file.
