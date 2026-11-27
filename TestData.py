"""L 30/08/24
This is a dataclass to store all the data concerning a test.

"""
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import time
from typing import Iterable
from os import path, listdir
import pickle
import json

if __package__ is None or __package__ == '':
    from functions import read_inelastic_parameters
else:
    from .functions import read_inelastic_parameters


class TestReturnedValues:


    def __init__(self,dict_attributes : dict):
        for k,v in dict_attributes.items():
            setattr(self, k, np.array(v))





@dataclass
class TestParameters:

    ## Test parameters
    # Bicrystal definition
    euler_angles_1 : Iterable
    euler_angles_2 : Iterable
    elasticity_tensor_1 : Iterable
    elasticity_tensor_2 : Iterable
    volume_fraction_1 : float
    inelastic_parameters_file_1 : str
    inelastic_parameters_1 : dict
    inelastic_parameters_file_2 : str
    inelastic_parameters_2 : dict


    #Test parameters
    imposed_strain_rate : float
    loading_axis : Iterable
    time_step : float
    max_iterations : int

    euler_angles_sequence: str

    def __post_init__(self):
        """
        Handles the inelastic properties, if a file name corresponding to on of the prefab material property is provided
        it will use it to define the inelastic parameters. If a file path is provided this file will be used to generate
        the parameters else if it is set to None the given inelastic parameters will kept.
        Returns:

        """

        path2_mc_parameters_dir = path.join(path.dirname((path.abspath(__file__))),r"data\MC_parameters")
        prebuild_mc_parameters = [f[:-4] for f in listdir(path2_mc_parameters_dir) if f[-4:]==".txt"]

        #if len(self.inelastic_parameters_1) == 0:
        if self.inelastic_parameters_1 is None :

            if self.inelastic_parameters_file_1 in prebuild_mc_parameters:
                path2_mc_parameters = path.join(path2_mc_parameters_dir,self.inelastic_parameters_file_1+".txt")
                self.inelastic_parameters_1 = read_inelastic_parameters(path2_mc_parameters)
            elif self.inelastic_parameters_file_1 == "":
                self.check_valid_inelastic_parameters()
            else :
                try :
                    self.inelastic_parameters_1 = read_inelastic_parameters(self.inelastic_parameters_file_1)
                except FileNotFoundError:
                    raise FileNotFoundError(f"The file {self.inelastic_parameters_file_1} was not found.\n"
                                            f"If the inelastic parameters are not in a file write {repr('')} in the"
                                            f"self.inelastic_parameters_file_1 field. ")

        # if len(self.inelastic_parameters_2) == 0:
        if self.inelastic_parameters_2 is None :
            if self.inelastic_parameters_file_2 in prebuild_mc_parameters:
                path2_mc_parameters = path.join(path2_mc_parameters_dir,self.inelastic_parameters_file_2+".txt")
                self.inelastic_parameters_2 = read_inelastic_parameters(path2_mc_parameters)
            elif self.inelastic_parameters_file_2 == "":
                self.check_valid_inelastic_parameters()
            else :
                try :
                    self.inelastic_parameters_2 = read_inelastic_parameters(self.inelastic_parameters_file_2)
                except FileNotFoundError:
                    raise FileNotFoundError(f"The file {self.inelastic_parameters_file_2} was not found.\n"
                                            f"If the inelastic parameters are not in a file write {repr('')} in the"
                                            f"self.inelastic_parameters_file_1 field. ")

    def check_valid_inelastic_parameters(self) -> bool:
        """
        Checks if all the needed parameters for the MC model are present

        Returns:

        """
        print(f"The inelastic parameters check function has not been implemented yet.\n"
              f"But here they are : {self.inelastic_parameters_1}\n{self.inelastic_parameters_2}\n")
        return True

    def __str__(self):
        res = (f"euler_angles_1: {self.euler_angles_1}\n"
               f"euler_angles_2: {self.euler_angles_2}\n"
               f"elasticity_tensor_1: {self.elasticity_tensor_1}\n"
               f"elasticity_tensor_2: {self.elasticity_tensor_2}\n"
               f"inelastic_parameters_file_1: {self.inelastic_parameters_file_1}\n"
               f"inelastic_parameters_1: {self.inelastic_parameters_1}\n"
               f"inelastic_parameters_file_2: {self.inelastic_parameters_file_2}\n"
               f"inelastic_parameters_2: {self.inelastic_parameters_2}\n"
               f"volume_fraction_1: {self.volume_fraction_1}\n"
               f"euler_angles_sequence: {self.euler_angles_sequence}\n"
               f"imposed_strain_rate: {self.imposed_strain_rate}\n"
               f"loading_axis: {self.loading_axis}\n"
               f"time_step: {self.time_step}\n"
               f"max_iterations: {self.max_iterations}\n")
        return res





def get_git_version() -> str:

    # try :
    #     git_version: str = git.Repo("/").head.object.hexsha
    # except git.InvalidGitRepositoryError:
    #     git_version: str = "Unknown"

    # return git_version
    return "Unknown"

@dataclass
class TestMeta:

    #Meta
    date_time : str = field(default_factory=lambda  : datetime.today().strftime('%d-%m-%Y %H:%M:%S'))
    software_version : str = get_git_version()
    calculation_time : float = time.time()
    length_of_objects : list = field(default_factory=list)
    label : str = field(default_factory=str)

    def calculate_time(self)->None:
        self.calculation_time = time.time() - self.calculation_time

    def set_label(self,label:str|None)->None:
        if label is None:
            self.label = self.date_time.replace(" ","_").replace(":","")
        else:
            self.label = "-".join((label,self.date_time.replace(" ","_").replace(":","")))

    def __str__(self):
        return f"Name : {self.label}\nDate : {self.date_time}\nVersion : {self.software_version}\nCalculation time : {self.calculation_time}"


@dataclass
class TestData:
    Meta: TestMeta
    Parameters: TestParameters
    Returned_Values : TestReturnedValues

    def declare_number_of_attributes(self):
        self.Meta.length_of_objects.append(len(self.Meta.__dict__))
        self.Meta.length_of_objects.append(len(self.Parameters.__dict__))
        self.Meta.length_of_objects.append(len(self.Returned_Values.__dict__))

    def make_filepath(self,directory:str)->str:
        file_name = self.Meta.label
        return f"{directory}\\{file_name}"

    def save(self,directory):
        filepath = self.make_filepath(directory)
        self.declare_number_of_attributes()
        np.savez_compressed(filepath,**self.Meta.__dict__,**self.Parameters.__dict__,**self.Returned_Values.__dict__)

    def for_test_param_table(self) -> list:
        """
        Returns a list of parameters that is formated for the sql table test_parameters
        Returns:
        """



        direction = self.Parameters.loading_axis
        direction = direction / np.linalg.norm(direction)
        s_direction = json.dumps(direction.tolist())
        direction_label = self.Meta.label.split("_")[5].split("-")[0]

        s_requested_snapshots = json.dumps(self.Returned_Values.L_requested_snapshot_pstrain[:, 0].tolist())


        l_test_param_table = [self.Parameters.imposed_strain_rate,self.Parameters.time_step,
                              self.Parameters.max_iterations,s_direction,direction_label,
                              self.Parameters.volume_fraction_1,s_requested_snapshots]

        return l_test_param_table

    def for_test_results_table(self) -> list:
        """
        Returns a list of parameters that is formated for the sql table test_results
        ID mat is set to 0 automatically because there is no other material.
        The last element of the list is a pickled dictionnary containing :

            In the pickled dictionary : Stress_macroscopic_tensor, Stress_crystal_1_tensor, Stress_crystal_2_tensor, Strain_macroscopic_tensor,
        Strain_crystal_1_tensor, Strain_crystal_2_tensor, Strain_plastic_macroscopic_tensor, Strain_plastic_crystal_1_tensor,
        Strain_plastic_crystal_2_tensor, Resolved_shear_stress, Slip_rate

        Returns:

        """
        l_label = self.Meta.label.split("_")
        idbic = int(l_label[1])
        direction_label = l_label[5].split("-")[0]

        l_test_results_table = [None, None, idbic, 0, direction_label, None]