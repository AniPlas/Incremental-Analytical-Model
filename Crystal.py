#L
from collections.abc import Iterable

import numpy as np
from scipy.spatial.transform import Rotation as R
from os import path



from functions import (read_slip_systems, read_inelastic_parameters,
                                     construction_isotropic_elastic_constant_tensor_voigt,
                                     conversion_tensor4_from_voigt, \
                                     conversion_tensor4_2_voigt, conversion_tensor_deformation_2_voigt, \
                                     conversion_tensor2_from_voigt, calculate_directional_young_modulus,
                                     conversion_tensor2_from_voigt_fast)

class Crystal:
    ## Constant of the constitutive equation values for copper crystals from (Méric, Cailletaud, et Gaspérini 1994) table 3
    # viscous effect
    K : float # (MPa)
    n : float

    # kinematic hardening
    c : float  # (MPa)
    d : float
    phi : float
    delta : float

    # isotropic hardening
    r0 : float  # (MPa)
    b1 : float
    b2 : float
    Q1 : float  # (MPa)
    Q2 : float  # (MPa)

    # Hardening matrix
    H1 : float
    H2 : float
    H3 : float
    H4 : float
    H5 : float
    H6 : float

    def __init__(self, euler_angles : Iterable[float], component_elasticity_tensor : Iterable[float],
                 parameters_constitutive_equation : dict,
                 path_slip_systems :str | None = None,
                 seq :str = "ZXZ") -> None :
        """
        
        Args:
            euler_angles (list[float]): the three angel characterising the crystal's disorientation
            component_elasticity_tensor (list[float]): Should have the form [c11,C12,c44]
            parameters_constitutive_equation (dict): Dict containing the parameters to the constitutive equation
            path_slip_systems (str): path to the txt file containing the slip systems
            seq (str): the sequence of axis of the disorientation with the euler angels.
        """

        self.t_compliance_tensor_global_voigt : np.ndarray|None = None
        self.t_elasticity_tensor_global_voigt : np.ndarray|None = None
        self.t_elasticity_tensor_voigt = construction_isotropic_elastic_constant_tensor_voigt(*component_elasticity_tensor)
        self.l_directional_young_modulus : list[float] = []

        # Extracting the slip systems' direction and normal vectors
        if path_slip_systems is None:
            path_slip_systems = r"data\CFC12SYST.txt"
        self.l_slip_normal_local,self.l_slip_direction_local = read_slip_systems(path_file=path_slip_systems)
        self.normalize_slip_system()
        self.l_slip_direction_global : np.ndarray|None= None
        self.l_slip_normal_global : np.ndarray|None= None
        self.l_symmetric_schmid_global : np.ndarray|None = None
        self.l_antisymmetric_schmid_global : np.ndarray|None = None

        # Rotate the crystal according to the Euler angles and calculate the tensors in the global frame.
        self.rotation_sequence :str = seq #the sequence of axis for the rotation with euler angles
        self.rotation : R|None = None
        self.rotate_crystal(euler_angles=euler_angles)


        for k,v in parameters_constitutive_equation.items():
            self.__setattr__(k, v)

        self.hardening_matrix: np.ndarray|None = None
        self.construct_hardening_matrix()
        self.l_alpha = [np.zeros(
            12)]  # one value for each slip system for each time step, initialized at zero (12 slip systems for copper)
        self.l_kinematic_hardening = list()  # one value for each slip system for each time step
        self.l_isotropic_hardening = list()  # one value for each slip system for each time step

        ## Values during the test
        self.l_stress_voigt = [np.zeros(6)]
        self.l_strain_voigt = [np.zeros(6)]
        self.l_strain_elastic_voigt = [np.zeros(6)]
        self.l_strain_plastic_voigt = [np.zeros(6)]
        self.l_strain_plastic_rate_voigt = [np.zeros(6)]
        self.l_rotation_elastic_rate = list()
        self.l_rotation_plastic_rate = list()

        self.l_slip_rate = [np.zeros(12)]  # list of the slip rate associated with each slip system
        self.l_v_value = [np.zeros(12)]
        self.l_resolved_shear_stress = list()

    def rotate_crystal(self, euler_angles:list[float]):
        """
        This function carries the initial rotation of the crystal from the given euler angles.
        It also calculates the elasticity, compliance and Schmid tensors in the global system. 
        Args:
            euler_angles (list[float]): The three euler angles defining the crystal's disorientation they are given in degrees.

        Returns:

        """
        
        self.create_rotation(euler_angles=euler_angles)
        self.get_elasticity_tensor_global_ref()
        self.t_compliance_tensor_global_voigt = np.linalg.inv(self.t_elasticity_tensor_global_voigt)
        self.l_slip_normal_global = self.get_vectors_in_global_ref(self.l_slip_normal_local)
        self.l_slip_direction_global = self.get_vectors_in_global_ref(self.l_slip_direction_local)
        self.get_global_symmetric_schmid_tensor()
        self.get_global_antisymmetric_schmid_tensor()

    def create_rotation(self, euler_angles : list[float]) -> None :
        """Gives the rotation as a scipy rotation. The angles are should be given in degrees.
        """
        self.rotation = R.from_euler(self.rotation_sequence, euler_angles, degrees=True)
    
    def additional_rotation(self, time_step:float) ->None :
        """This function is called when the transformations in the crystal have a rotational component.
        It updates the crystal by recalculating its properties in the global reference system.
        It just makes the product between the matrix of the old rotation and the new one.

        The updated properties are :
        t_elasticity_tensor_global_voigt
        t_compliance_tensor_global_voigt
        l_symmetric_schmid_global
        l_antisymmetric_schmid_global
        Args:
            time_step(float) : time between two increment during the test
        """
        
        self.rotation = R.from_matrix(self.rotation.as_matrix() @ (self.l_rotation_elastic_rate[-1] * time_step + np.identity(3)))
        self.get_elasticity_tensor_global_ref()
        self.t_compliance_tensor_global_voigt = np.linalg.inv(self.t_elasticity_tensor_global_voigt)
        self.l_slip_normal_global = self.get_vectors_in_global_ref(self.l_slip_normal_local)
        self.l_slip_direction_global = self.get_vectors_in_global_ref(self.l_slip_direction_local)
        self.get_global_symmetric_schmid_tensor()
        self.get_global_antisymmetric_schmid_tensor()


    def get_vectors_in_global_ref(self,vector_array : np.ndarray) -> np.ndarray :
        """
        Rotates the array of vectors to have their expression in the global system.
        Mainly used to obtain the expression of the slip's normal and direction vectors in the global system.
        Args:
            vector_array (np.ndarray): the array of vectors to be rotated. Should be shape (n,3) with n the number of vectors.

        Returns:
            np.ndarray : rotated normal vectors, in the global system

        """
        _r_t = np.transpose(self.rotation.as_matrix())
        return np.matmul(vector_array, _r_t)
    

    def get_elasticity_tensor_global_ref(self):
        """base change of an order 4 matrix. Usually used to rotate the elasticity tensor to have its expression in the global system.

        Returns:
            np.array: _description_
        """
        if self.t_elasticity_tensor_global_voigt is None:
            c4 = conversion_tensor4_from_voigt(self.t_elasticity_tensor_voigt)
            _r = self.rotation.as_matrix()
            c4_global = np.zeros(c4.shape)
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for m in range(3):
                            for t in range(3):
                                for u in range(3):
                                    for v in range(3):
                                        for w in range(3):
                                            c4_global[i,j,k,m] = c4_global[i,j,k,m] + c4[t,u,v,w]*_r[i,t]*_r[j,u]*_r[k,v]*_r[m,w]
            self.t_elasticity_tensor_global_voigt = conversion_tensor4_2_voigt(c4_global)
    
    def normalize_slip_system(self):
        """
        Normalizes the slip systems' normal and direction vectors.
        Returns:

        """
        for i in range(12):
            self.l_slip_normal_local[i] = self.l_slip_normal_local[i] / np.linalg.norm(self.l_slip_normal_local[i])
            self.l_slip_direction_local[i] = self.l_slip_direction_local[i] / np.linalg.norm(self.l_slip_direction_local[i])
    

    def calculate_plastic_strain_rate(self, time_step :float= None):
        """Returns the plastic strain rate. The calculation is done with the Schmid tensor and the slip rates.
        If the time step is provided also calculates the total plastic strain in the crystal.

        Args:
            time_step (float): The time step used for the test, if provided the total plastic strain is calculated.


        Returns:
            np.array: _description_
        """
        strain_plastic_rate = np.zeros((3,3))
        for i,slip_rate in enumerate(self.l_slip_rate[-1]):
            strain_plastic_rate += self.l_symmetric_schmid_global[i] * slip_rate

        self.l_strain_plastic_rate_voigt.append(conversion_tensor_deformation_2_voigt(strain_plastic_rate))
        if not time_step is None:
            self.l_strain_plastic_voigt.append(self.l_strain_plastic_voigt[-1] + self.l_strain_plastic_rate_voigt[-1] * time_step)
    
    def calculate_elastic_strain_voigt(self) -> None :
        """Calculates the elastic strain from the stress and the compliance tensors in Voigt notations.
        Args:

        Returns:
            The elastic stress tensor in Voigt notations (e1,e2,e3,2e4,2e5,2e6) np.array: _description_
        """
        strain_elastic= np.matmul(self.t_compliance_tensor_global_voigt, self.l_stress_voigt[-1])
        self.l_strain_elastic_voigt.append(strain_elastic)

    def calculate_strain_total(self)->None:
        """
        Calculates the total strain in the crystal. All tensors are in Voigt notation.
        Returns:
        """

        self.l_strain_voigt.append(self.l_strain_elastic_voigt[-1] + self.l_strain_plastic_voigt[-1])
    

    def get_global_symmetric_schmid_tensor(self) -> np.ndarray :
        """Returns an array containing all the symmetric Schmid tensors, one for each slip system
        in the global referential.

        Returns:
            np.ndarray: _description_
        """
        
        self.l_symmetric_schmid_global = np.zeros((len(self.l_slip_normal_global), 3, 3))
        
        for i, (n,b) in enumerate(zip(self.l_slip_normal_global,self.l_slip_direction_global)):
            self.l_symmetric_schmid_global[i, :, :] = 0.5 * (np.outer(n, b) + np.outer(b, n))
        
        return self.l_symmetric_schmid_global
    
    def get_global_antisymmetric_schmid_tensor(self) -> np.ndarray :
        """Returns the array containing all the antisymmetric Schmid tensors, one for each slip system
        in the global reference system.
        This array allows for the calculation of the plastic rotation rate.

        Returns:
            np.ndarray: _description_
        """

        self.l_antisymmetric_schmid_global = np.zeros((len(self.l_slip_normal_global), 3, 3))
        
        for i, (n,b) in enumerate(zip(self.l_slip_normal_global,self.l_slip_direction_global)):
            self.l_antisymmetric_schmid_global[i, :, :] = 0.5 * (np.outer(b, n) - np.outer(n, b))
        
        return self.l_antisymmetric_schmid_global
    
    def calculate_resolved_shear_stress(self)->None:
        """Calculates the projection of the stress tensor on the symmetric Schmid tensor of each system in the global referential.
        Returns the list of the resolved shear stresses.
        Returns:
            _type_: _description_
        """
        
        resolved_shear_stress = np.zeros(self.l_symmetric_schmid_global.shape[0])
        
        for i,sR in enumerate(self.l_symmetric_schmid_global):
            resolved_shear_stress[i]= np.sum(sR * conversion_tensor2_from_voigt_fast(self.l_stress_voigt[-1], b_strain=False))

        self.l_resolved_shear_stress.append(resolved_shear_stress)


    def construct_hardening_matrix(self)->None:
        """
        The hardening matrix is taken from table 3 of (Méric, Cailletaud, et Gaspérini 1994)
        It is used to model the hardening caused by the interactions between the slip systems.
        Returns:

        """

        _diag_block = np.ones((3, 3)) * self.H2
        self.hardening_matrix = np.kron(np.eye(4), _diag_block) + np.diag(np.ones(12))*(self.H1-self.H2)

        l_coord_h_3 = [(1, 9), (1, 11), (2, 5), (2, 12), (3, 6), (3, 8), (4, 9), (4, 11), (5, 7), (6, 10), (7, 12), (8, 10)]
        l_coord_h_4 = [(1, 4), (2, 7), (3, 10), (5, 12), (6, 8), (9, 11)]
        l_coord_h_5 = [(1, 5), (1, 6), (1, 7), (1, 10), (2, 4), (2, 8), (2, 9), (2, 10), (3, 4), (3, 7), (3, 11), (3, 12),
                (4, 8), (4, 12), (5, 8),
                (5, 10), (5, 11), (6, 7), (6, 9), (6, 12), (7, 11), (8, 11), (9, 10), (9, 12)]
        l_coord_h_6 = [(1, 8), (1, 12), (2, 6), (2, 11), (3, 5), (3, 9), (4, 7), (4, 10), (5, 9), (6, 11), (7, 10), (8, 12)]

        l_coord_h = [l_coord_h_3, l_coord_h_4, l_coord_h_5, l_coord_h_6]
        for lh, lh_value in zip(l_coord_h,[self.H3,self.H4,self.H5,self.H6]):
            for coord in lh:
                self.hardening_matrix[coord[0] - 1, coord[1] - 1] = lh_value
                self.hardening_matrix[coord[1] - 1, coord[0] - 1] = lh_value

    def calculate_kinematic_hardening(self, time_step)-> None:
        """
        #TODO Need to change the used formula based on the parameters used.
        Args:
            time_step ():

        Returns:

        """

        _new_alpha = self.l_alpha[-1]+time_step*(self.l_slip_rate[-1]-self.d*self.l_alpha[-1]*abs(self.l_slip_rate[-1])*(self.phi+(1-self.phi)*np.exp(-self.delta*self.l_v_value[-1])))
        self.l_alpha.append(_new_alpha)
        self.l_kinematic_hardening.append(self.c * self.l_alpha[-1])

    def calculate_isotropic_hardening(self)->None:
        """
        Calculates the isotropic hardening value inside the crystal, according to the formula in table 1 of (Méric, Cailletaud, et Gaspérini 1994)
        Returns:

        """
        _vect = self.Q1 * (1 - np.exp(-self.b1 * self.l_v_value[-1])) + self.Q2 * (1 - np.exp(-self.b2 * self.l_v_value[-1]))
        self.l_isotropic_hardening.append(self.hardening_matrix @ _vect + self.r0)

    def calculate_slip_rate(self, time_step:float) -> None:
        """Calculates the slip rate in each slip system. This function uses the formula eq.35 (Tsekpuia et al. 2023).
        For now :
         (see ref 34 de (Méric, Cailletaud, et Gaspérini 1994))

        This formula and the parameters are taken from (Méric, Cailletaud, et Gaspérini 1994)
        
        Args :
            time_step (float): the time step between each test increment.


        Returns:
            np.array: One dimensional array containing the slip rates in each system the order must correspond
             to the order in the entered slip system vectors file
        """
        self.l_v_value.append(self.l_v_value[-1] + abs(self.l_slip_rate[-1]) * time_step)
        self.calculate_kinematic_hardening(time_step)
        self.calculate_isotropic_hardening()
        
        _temp = (abs(self.l_resolved_shear_stress[-1] - self.l_kinematic_hardening[-1]) - self.l_isotropic_hardening[-1]) / self.K
        # Macaulay brackets
        _temp[_temp<0] = 0
        
        self.l_slip_rate.append(_temp ** self.n * np.sign(self.l_resolved_shear_stress[-1] - self.l_kinematic_hardening[-1]))
        

    
    def calculate_plastic_rotation_rate(self)-> None:
        """Calculate the plastic rotation rate with slip rate in each system.
        The self.l_slip_rate need to have been calculated beforehand.

        Returns:
        """
        _wp_dt = np.zeros(self.l_antisymmetric_schmid_global.shape)
        
        for i,srs in enumerate(self.l_antisymmetric_schmid_global):
            _wp_dt[i] = srs*self.l_slip_rate[-1][i]

        self.l_rotation_plastic_rate.append(np.sum(_wp_dt,axis=0))


    def calculate_elastic_rotation_rate(self)-> None:
        pass

    def calculate_directional_young_modulus(self, direction : np.ndarray) -> None:

        """
        The directional young modulus is the ratio between the stress and strain tensor projected in the direction d
        during the linear elastic regim. It is a function of the compliance tensor's coefficients and the direction's
        coefficient.
        The direction is assumed to be given in the global frame of reference.
        The function gets the compliance tensor in the global frame and calculates the directional young modulus there. It should be the
        same in all frame of reference anyway.
        Args:
            direction:

        Returns:

        """

        direction_n = direction / np.linalg.norm(direction)

        compliance_tensor = conversion_tensor4_from_voigt(self.t_compliance_tensor_global_voigt, True)

        self.l_directional_young_modulus.append(calculate_directional_young_modulus(compliance_tensor, direction_n))

    def get_crystal_descriptor(self)->list[np.array]:

        res = (self.l_stress_voigt, self.l_strain_voigt, self.l_strain_elastic_voigt, self.l_strain_plastic_voigt, self.l_strain_plastic_rate_voigt,
               self.l_slip_rate, self.l_resolved_shear_stress, self.l_directional_young_modulus)
        return [np.array(i) for i in res]

if __name__ == "__main__":
        
    pass