"""L 18/04/2024
Contains the functions concerning the bicrystal
It represents the association of two crystals.
"""
from typing import Tuple, Any

import numpy as np
from dataclasses import dataclass
from typing import Iterable



from Crystal import Crystal
from functions import conversion_tensor2_2_voigt, construct_stress_tensor, \
comparison_shear_stress_to_critical_value, calculate_tresca_stress, calculate_von_mises_stress, \
conversion_tensor_deformation_2_voigt, calculate_directional_young_modulus, \
conversion_deformation_tensor_from_voigt, calculate_tensor_in_direction, conversion_tensor4_from_voigt, \
conversion_tensor2_from_voigt_fast
from TestData import TestReturnedValues

@dataclass
class HighJackValue:
    
    module_young = list()

class Bicrystal:
    """
    This class stores all the data concerning the tested bicrystal, its two crystals and the laws to obtain the effective
    values from them.

    I should have made physical_body main class that is inherited by bicrystal and crystal.
    """
    
    
    def __init__(self, euler_angle1: Iterable, euler_angle2: Iterable,
                 component_elasticity_tensor_1 : Iterable[float], component_elasticity_tensor_2 : Iterable[float],
                 inelastic_parameters_1 : dict, inelastic_parameters_2 : dict,
                 f: float = 0.5) -> None:

        # Creation of the two crystal objects
        self.Cristal1 : Crystal|None = None
        self.Cristal2 : Crystal|None = None
        self.creation_crystals(euler_angle1, euler_angle2,
                               component_elasticity_tensor_1, component_elasticity_tensor_2,
                               inelastic_parameters_1,inelastic_parameters_2)

        ## Initialization  of the bicrystal's properties
        self.f: float = f  # Volume fraction of crystal 1
        self.G: np.ndarray = self.construction_tensor_g(self.Cristal1.t_compliance_tensor_global_voigt, self.Cristal2.t_compliance_tensor_global_voigt, self.f)  # Tensor for the calculation of the incompatibility stresses
        # Effective compliance tensor of the bicrystal
        self.t_compliance_effective_voigt: np.ndarray = self.calculate_effective_compliance_tensor_voigt(
            self.Cristal1.t_compliance_tensor_global_voigt,self.Cristal2.t_compliance_tensor_global_voigt,self.f,self.G
        )
        # Effective elasticity tensor of the bicrystal
        self.t_elasticity_effective_voigt: np.ndarray = self.calculate_effective_elasticity_tensor_voigt(
            self.t_compliance_effective_voigt)

        # Directional effective young modulus in the loading direction
        self.l_directional_young_modulus : list[float] = []

        # Initialization of the bicrystal's mechanical values
        self.l_strain_effective_voigt : list[np.ndarray] = [np.zeros(6)] # list of the effective strains
        self.l_stress_effective_voigt : list[np.ndarray] = [np.zeros(6)] # list of the effective stress
        self.l_strain_plastic_rate_effective_voigt : list[np.ndarray] = [np.zeros(6)] # list of the effective plastic strain rates
        self.l_strain_elastic_effective_voigt : list[np.ndarray] = [np.zeros(6)] #list of the effective elastic strain
        self.l_strain_plastic_effective_voigt : list[np.ndarray] = [np.zeros(6)] # list of the effective plastic strain
        self.Strain_macroscopic_voigt: np.ndarray = np.zeros(6)  # Effective strain tensor in the bicrystal

        # Initialisation of the yield stress calculations
        self.yield_stress : list[float] = [0, 0,
                             0]  # The first element is the yield stress, the second the total strain at yield stress, and last the corresponding increment
        self.l_stress_specific_pstrain : list[np.ndarray] = list()
    
    def creation_crystals(self, euler_angles_1 : Iterable, euler_angles_2 :Iterable,
                          component_elasticity_tensor_1 : Iterable[float], component_elasticity_tensor_2 : Iterable[float],
                          inelastic_parameters_1 : dict,inelastic_parameters_2 : dict):
        """
        Creates the two crystal objects for the bicrystal. In a future development there will be a possibility to create
        n number of crystals.
        Args:
            euler_angles_1 (list): list containing the three euler angles that defines the crystal 1 disorientation.
            euler_angles_2 (list): list containing the three euler angles that defines the crystal 2 disorientation.
            component_elasticity_tensor_1 (list[float]): The elastic modules that defines the crystal 1 elastic tensor.
            component_elasticity_tensor_2 (list[float]): The elastic modules that defines the crystal 2 elastic tensor.
            inelastic_parameters_1 (dict): Dictionary containing crystal 1's inelastic parameters
            inelastic_parameters_2 (dict): Dictionary containing crystal 2's inelastic parameters


        Returns: The two crystal objects.

        """
        
        self.Cristal1 = Crystal(euler_angles_1, component_elasticity_tensor_1,inelastic_parameters_1)
        self.Cristal2 = Crystal(euler_angles_2, component_elasticity_tensor_2,inelastic_parameters_2)

    @staticmethod
    def construction_tensor_g(s1: np.ndarray, s2: np.ndarray, f: float) -> np.ndarray:
        """
        Create the G tensor which is used in the calculation of the incompatibility stresses in both crystals.
        It is also used to calculate the effective mechanical values in the bicrystal.
        The formula is taken form eq. 7 (Richeton 2022).

        Args:
            s1 (np.ndarray): Compliance tensor of the first crystal, in Voigt notation and in the global reference frame.
            s2 (np.ndarray): Compliance tensor of the second crystal, in Voigt notation and in the global reference frame.
            f (float): Volume fraction of the first crystal.

        Returns:

        """

        ss = (1 - f) * s1 + f * s2
        den = ss[0, 0] * ss[2, 4] ** 2 + ss[2, 2] * ss[0, 4] ** 2 + ss[4, 4] * ss[0, 2] ** 2 - ss[0, 0] * ss[2, 2] * ss[
            4, 4] - 2 * ss[0, 2] * ss[0, 4] * ss[2, 4]

        g = np.zeros([6, 6])
        g[0, 0] = (ss[2, 4] ** 2 - ss[2, 2] * ss[4, 4]) / den
        g[2, 2] = (ss[0, 4] ** 2 - ss[0, 0] * ss[4, 4]) / den
        g[4, 4] = (ss[0, 2] ** 2 - ss[0, 0] * ss[2, 2]) / den
        g[0, 2] = (ss[0, 2] * ss[4, 4] - ss[0, 4] * ss[2, 4]) / den
        g[0, 4] = (ss[0, 4] * ss[2, 2] - ss[0, 2] * ss[2, 4]) / den
        g[2, 4] = (ss[2, 4] * ss[0, 0] - ss[0, 2] * ss[0, 4]) / den
        g[2, 0] = g[0, 2]
        g[4, 0] = g[0, 4]
        g[4, 2] = g[2, 4]

        return g

    def calculate_elastic_incompatibility_stress_voigt(self, stress_tensor : np.ndarray) -> tuple :
        """Calculates the incompatibility stress in the bicrystal using equation eq. 6 de (Richeton 2022).
        Args:
            stress_tensor (np.ndarray): The effective stress tensor in the bicrystal in Voigt notation.

        Returns:
            tuple: Stresses in crystal 1 and 2 in Voigt notation.
        """

        compliance_tensor_1 = self.Cristal1.t_compliance_tensor_global_voigt
        compliance_tensor_2 = self.Cristal2.t_compliance_tensor_global_voigt

        plastic_strain_1 = self.Cristal1.l_strain_plastic_voigt[-1]
        plastic_strain_2 = self.Cristal2.l_strain_plastic_voigt[-1]
        
        stress_tensor_voigt_1 = stress_tensor + (1-self.f)*self.G@((compliance_tensor_2-compliance_tensor_1) @ stress_tensor + (plastic_strain_2 - plastic_strain_1))
        stress_tensor_voigt_2 = stress_tensor - self.f*self.G@((compliance_tensor_2-compliance_tensor_1) @ stress_tensor + (plastic_strain_2 - plastic_strain_1))
        
        return stress_tensor_voigt_1, stress_tensor_voigt_2
    

    def calculate_effective_plastic_strain_rate(self)->np.ndarray:
        """ /!\\ This function is deprecated since it does not follow the equation correctly
        It is only valide when the compliance tensor is time independant.
        The correct function is calculate_effective_plastic_strain and to then calculate the rate from that.
        Calculates the effective plastic strain rate in the bicrystal
        from the plastic strain rates in the crystal 1 and 2.
        The formula used is from eq 11. in (Richeton 2022)

        Args:

        Returns:
            np.ndarray: The effective plastic strain in the bicrystal in voigt notation
        """
        plastic_strain_rate_mean = self.Cristal1.l_strain_plastic_rate_voigt[-1] * self.f + (1 - self.f) * self.Cristal2.l_strain_plastic_rate_voigt[-1]
        t_compliance_1 = self.Cristal1.t_compliance_tensor_global_voigt
        t_compliance_2 = self.Cristal2.t_compliance_tensor_global_voigt
        plastic_strain_rate_effective_voigt = np.zeros(6)
        plastic_strain_rate_effective_voigt += plastic_strain_rate_mean
        for i in range(6):
            for k in range(6):
                for j in range(6):
                    plastic_strain_rate_effective_voigt[i] += (-self.f * (1-self.f) * (t_compliance_2[i,k]-t_compliance_1[i,k]) * self.G[k,j]
                                                               * (self.Cristal2.l_strain_plastic_rate_voigt[-1][j] - self.Cristal1.l_strain_plastic_rate_voigt[-1][j]))
        
        return plastic_strain_rate_effective_voigt

    def calculate_effective_plastic_strain(self) -> np.ndarray:
        """Calculates the effective plastic strain in the bicrystal
        from the plastic strain in the crystal 1 and 2.
        The formula used is from eq 11. in (Richeton 2022)

        Args:

        Returns:
            np.ndarray: The effective plastic strain in the bicrystal in voigt notation
        """
        plastic_strain_mean = self.Cristal1.l_strain_plastic_voigt[-1] * self.f + (1 - self.f) * \
                                   self.Cristal2.l_strain_plastic_voigt[-1]
        t_compliance_1 = self.Cristal1.t_compliance_tensor_global_voigt
        t_compliance_2 = self.Cristal2.t_compliance_tensor_global_voigt
        plastic_strain_effective_voigt = np.zeros(6)
        plastic_strain_effective_voigt += plastic_strain_mean
        for i in range(6):
            for k in range(6):
                for j in range(6):
                    plastic_strain_effective_voigt[i] += (
                                -self.f * (1 - self.f) * (t_compliance_2[i, k] - t_compliance_1[i, k]) * self.G[k, j]
                                * (self.Cristal2.l_strain_plastic_voigt[-1][j] -
                                   self.Cristal1.l_strain_plastic_voigt[-1][j]))

        return plastic_strain_effective_voigt

    @staticmethod
    def calculate_effective_compliance_tensor_voigt(t_compliance_1 : np.ndarray, t_compliance_2 : np.ndarray,
                                                    volume_fraction_1 : float, g : np.ndarray) -> np.ndarray:
        """Uses the formula eq.18 from (Tsekpuia et al. 2023) to calculate the effective compliance tensor in the bicrystal.
        The crystals' compliance tensors need to be expressed in the global reference system.
        Args:
            t_compliance_1 (np.ndarray): The compliance tensor in the Crystal 1 in Voigt notation in global reference system.
            t_compliance_2 (np.ndarray): The compliance tensor in the Crystal 2 in Voigt notation in global reference system.
            volume_fraction_1 (float): The volume fraction of Crystal 1.
            g (np.ndarray): The incompatibility tensor of the bicrystal.

        Returns:
            _type_: Bicrystal effective compliance tensor.
        """
        t_compliance_mean = volume_fraction_1*t_compliance_1+(1-volume_fraction_1)*t_compliance_2
        t_compliance_step = t_compliance_2-t_compliance_1
        incompatibility_term = volume_fraction_1*(1-volume_fraction_1)*t_compliance_step@g@t_compliance_step
        
        return t_compliance_mean - incompatibility_term

    @staticmethod
    def calculate_effective_elasticity_tensor_voigt(t_effective_compliance_tensor : np.ndarray)->np.array:
        """ Calculates the effective elasticity tensor by inverting the effective compliance tensor.

        Args:
            t_effective_compliance_tensor (np.ndarray): The effective compliance tensor in the bicrystal in Voigt notation.

        Returns:
            np.ndarray: Bi-crystal's effective elasticity tensor.
        """

        return np.linalg.inv(t_effective_compliance_tensor)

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

        compliance_tensor = conversion_tensor4_from_voigt(self.t_compliance_effective_voigt, True)

        self.l_directional_young_modulus.append(calculate_directional_young_modulus(compliance_tensor, direction_n))



    def convert_bicrystal_2_data(self, additional_values: dict = None) -> TestReturnedValues:
        """
        Takes a Bicrystal object and extracts the return values of the test to create a TestReturnedValues object.
        Args:
            additional_values (dict): a dictionary containing additional values that will be past to the TestReturnedValues object.

        Returns: TestReturnedValues object
        """

        attribute_dictionary = {  # Calculated values
            "L_stress_macroscopic": self.l_stress_effective_voigt,
            "L_strain_macroscopic": self.l_strain_effective_voigt,
            "L_strain_elastic_macroscopic": self.l_strain_elastic_effective_voigt,
            "L_strain_plastic_macroscopic": self.l_strain_plastic_effective_voigt,
            "L_stress_1": self.Cristal1.l_stress_voigt,
            "L_strain_1": self.Cristal1.l_strain_voigt,
            "L_strain_elastic_1": self.Cristal1.l_strain_elastic_voigt,
            "L_strain_plastic_1": self.Cristal1.l_strain_plastic_voigt,
            "L_stress_2": self.Cristal2.l_stress_voigt,
            "L_strain_2": self.Cristal2.l_strain_voigt,
            "L_strain_elastic_2": self.Cristal2.l_strain_elastic_voigt,
            "L_strain_plastic_2": self.Cristal2.l_strain_plastic_voigt,
            "L_rotation_plastic_rate_1": self.Cristal1.l_rotation_plastic_rate,
            "L_rotation_elastic_rate_1": self.Cristal1.l_rotation_elastic_rate,
            "L_rotation_plastic_rate_2": self.Cristal2.l_rotation_plastic_rate,
            "L_rotation_elastic_rate_2": self.Cristal2.l_rotation_elastic_rate,
            "L_slip_rate_1": self.Cristal1.l_slip_rate,
            "L_resolved_shear_stress_1": self.Cristal1.l_resolved_shear_stress,
            "L_slip_rate_2": self.Cristal2.l_slip_rate,
            "L_resolved_shear_stress_2": self.Cristal2.l_resolved_shear_stress,
            "Yield_Stress": self.yield_stress,
            "Directional_YM_effective" : self.l_directional_young_modulus,
            "Directional_YM_1" : self.Cristal1.l_directional_young_modulus,
            "Directional_YM_2": self.Cristal2.l_directional_young_modulus,
            "L_requested_snapshot_pstrain" : self.l_stress_specific_pstrain
        }

        if additional_values is None:
            additional_values = {}

        return TestReturnedValues({**attribute_dictionary, **additional_values})

    def start_test(self, strain_rate : float, direction : np.array, time_step : float, iteration_limit : int = 10000,
                   l_plastic_strain_snapshot : list[float] = None, allow_rotation : bool = False)->TestReturnedValues:
        """This function manages the test on the bi-crystal. It is an incremental code.
        A strain rate is imposed, it can either be a compression or a traction.
        The rotation of the crystals can be taken into account.
        For now the loading axis is fixed to the z-axis.

        Args:
            l_plastic_strain_snapshot:
            strain_rate (float): _description_
            direction (list): Loading direction during the test, also indicates if it is a compression or a traction.
            it must be a list. For example for a compression along the x-axis direction = [-1,0,0]. #TODO check for the sign really corresponds to compression
            time_step (float): _description_
            iteration_limit (int, optional): _description_. Defaults to 10000.
            allow_rotation (bool): if true the rotations of the crystals will be taken into account
            Meaning that the orientation of the slip systems and the tensors will be recalculated each increments. Defaults to False.

        Returns:
            _type_: _description_
        """

        count = 0
        direction_n = direction/np.linalg.norm(direction)

        # Start by calculating the directional Young Modulus' for the three entities
        self.calculate_directional_young_modulus(direction_n)
        self.Cristal1.calculate_directional_young_modulus(direction_n)
        self.Cristal2.calculate_directional_young_modulus(direction_n)
        l_plastic_strain_snapshot = np.sort(l_plastic_strain_snapshot)
        idx_current_pvalue_watch = 0
        self.l_stress_specific_pstrain = [[] for p_strain_value in l_plastic_strain_snapshot]

        while count < iteration_limit:
            # Calculation of the increment of stress
            # Only one coefficient of the strain tensor increment is known (it depends on the loading direction)
            # if type(strain_rate) == np.ndarray:
            #     strain_rate_inc = strain_rate[count]
            # else :
            strain_rate_inc = strain_rate
            # The effective stress tensor is known and only has one non-null coefficient
            # It is calculated here
            # First need the directional Young's Modulus for the loading direction


            t_current_plastic_strain_rate_effective =conversion_tensor2_from_voigt_fast(self.l_strain_plastic_rate_effective_voigt[-1], b_strain=True)
            # Write the stress increment tensor
            # Shape of the stress increment tensor
            direction_n_line = direction_n.reshape((1,3))
            direction_n_arr = np.matmul(direction_n_line.transpose(), direction_n_line)
            direction_n_arr_voigt = conversion_tensor2_2_voigt(direction_n_arr)

            temp_tensor_voigt = np.matmul(self.t_compliance_effective_voigt, direction_n_arr_voigt)
            temp_tensor = conversion_tensor2_from_voigt_fast(temp_tensor_voigt, b_strain=True)
            inv_directional_young_modulus = np.matmul(direction_n,np.matmul(temp_tensor, direction_n))

            stress_value_increment = time_step * (strain_rate_inc - np.matmul(direction_n,np.matmul(t_current_plastic_strain_rate_effective,direction_n)) ) / inv_directional_young_modulus
            stress_effective_increment_voigt = conversion_tensor2_2_voigt(stress_value_increment * np.matmul( direction_n_arr.transpose(),direction_n_arr))

            # Calculation of the new effective stress
            self.l_stress_effective_voigt.append(
                self.l_stress_effective_voigt[-1] + stress_effective_increment_voigt)
            # Calculation of the new effective strain (here so that it uses the same plastic strain as the stress tensor)

            # Calculation of the stress in each crystal
            t_stress_1, t_stress_2 = self.calculate_elastic_incompatibility_stress_voigt(self.l_stress_effective_voigt[-1])
            self.Cristal1.l_stress_voigt.append(t_stress_1)
            self.Cristal2.l_stress_voigt.append(t_stress_2)
            # Calculation of the resolved shear stress in each slip systems.
            self.Cristal1.calculate_resolved_shear_stress()
            self.Cristal2.calculate_resolved_shear_stress()
            # Calculation of the slip rate in each system
            self.Cristal1.calculate_slip_rate(time_step)
            self.Cristal2.calculate_slip_rate(time_step)
            # Calculation of the increment of plastic strain rate and plastic strain in each crystal
            self.Cristal1.calculate_plastic_strain_rate(time_step)
            self.Cristal2.calculate_plastic_strain_rate(time_step)
            # Calculation of the effective plastic strain using equation 11. from (Richeton 2022)
            self.l_strain_plastic_effective_voigt.append(self.calculate_effective_plastic_strain())
            self.l_strain_plastic_rate_effective_voigt.append((self.l_strain_plastic_effective_voigt[-1] - self.l_strain_plastic_effective_voigt[-2])/time_step)
            # Calculation of the elastic strain in each crystal using Hook's law.
            self.Cristal1.calculate_elastic_strain_voigt()
            self.Cristal2.calculate_elastic_strain_voigt()
            # Calculation of the total strain in each crystal.
            self.Cristal1.calculate_strain_total()
            self.Cristal2.calculate_strain_total()
            # Calculation of the plastic rotation rate
            self.Cristal1.calculate_plastic_rotation_rate()
            self.Cristal2.calculate_plastic_rotation_rate()
            # Calculation of the elastic rotation rate
            self.Cristal1.l_rotation_elastic_rate.append(-self.Cristal1.l_rotation_plastic_rate[-1])
            self.Cristal2.l_rotation_elastic_rate.append(-self.Cristal2.l_rotation_plastic_rate[-1])

            if allow_rotation:
                # Rotation of the crystals
                self.Cristal1.additional_rotation(time_step)
                self.Cristal2.additional_rotation(time_step)
                # ReCalculation of the new G tensor
                self.G = self.construction_tensor_g(self.Cristal1.t_compliance_tensor_global_voigt, self.Cristal2.t_compliance_tensor_global_voigt, self.f)
                # ReCalculation of the effective compliance tensor
                self.t_compliance_effective_voigt = self.calculate_effective_compliance_tensor_voigt(
                    self.Cristal1.t_compliance_tensor_global_voigt, self.Cristal2.t_compliance_tensor_global_voigt, self.f, self.G)
                self.t_elasticity_effective_voigt = self.calculate_effective_elasticity_tensor_voigt(self.t_compliance_effective_voigt)

                #Recalculate the directional Young Modulus
                self.calculate_directional_young_modulus(direction_n)
                self.Cristal1.calculate_directional_young_modulus(direction_n)
                self.Cristal2.calculate_directional_young_modulus(direction_n)

            self.l_strain_elastic_effective_voigt.append(self.t_compliance_effective_voigt @ stress_effective_increment_voigt + self.l_strain_elastic_effective_voigt[-1])
            self.l_strain_effective_voigt.append(self.l_strain_plastic_effective_voigt[-1] + self.l_strain_elastic_effective_voigt[-1])
            # self.l_strain_effective_voigt.append(
            #     self.l_strain_plastic_effective_voigt[
            #         -1] + self.t_compliance_effective_voigt @ stress_effective_increment_voigt +
            #     self.l_strain_elastic_effective_voigt[-1])



            # Test if the yield stress has been reached with 0.2% strain criteria
            # current_plastic_strain = np.max(np.abs(self.l_strain_plastic_effective_voigt[-1]))
            current_plastic_strain = calculate_tensor_in_direction(conversion_tensor2_from_voigt_fast(self.l_strain_plastic_effective_voigt[-1], b_strain=True), direction_n)
            if not self.yield_stress[0]:
                if current_plastic_strain > 2e-3:
                    yield_stress = calculate_tensor_in_direction(conversion_tensor2_from_voigt_fast(self.l_stress_effective_voigt[-1], b_strain=False),direction_n)
                    yield_strain = calculate_tensor_in_direction(conversion_tensor2_from_voigt_fast(self.l_strain_effective_voigt[-1], b_strain=True),direction_n)
                    self.yield_stress = [yield_stress, yield_strain, count]

            if idx_current_pvalue_watch < len(l_plastic_strain_snapshot) :
                if current_plastic_strain >= l_plastic_strain_snapshot[idx_current_pvalue_watch]:
                    self.l_stress_specific_pstrain[idx_current_pvalue_watch] = (
                        np.hstack((l_plastic_strain_snapshot[idx_current_pvalue_watch], self.l_stress_effective_voigt[-1], self.l_strain_effective_voigt[-1], count)))
                    idx_current_pvalue_watch += 1




            
            count += 1

        for idx_snap, snapshot in enumerate(self.l_stress_specific_pstrain):
            if len(snapshot) == 0:
                self.l_stress_specific_pstrain[idx_snap] = [l_plastic_strain_snapshot[idx_snap]] + [-1] * 13

        print(f"Le yield stress est : {self.yield_stress}")
        return self.convert_bicrystal_2_data()



if __name__ == "__main__":
    pass
    
        