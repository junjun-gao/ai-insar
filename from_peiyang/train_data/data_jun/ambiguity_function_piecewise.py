import numpy as np
from copy import deepcopy
import json
import pdb

# Constant
WAVELENGTH = 0.056  # [unit:m]
H = 780000  # satellite vertical height[m]
Incidence_angle = 23 * np.pi / 180  # the local incidence angle
R = H / np.cos(Incidence_angle)  # range to the master antenna. test
m2ph = 4 * np.pi / WAVELENGTH

# with open("param.json") as f:
#     param_file = json.load(f)

# ------------------------------------------------
class Periodogram_estimation:
    # ------------------------------------------------
    # initial parameters
    # ------------------------------------------------
    def __init__(self, param_file):
        """initialize parameters

        Args:
            param_file (_type_): parameters about acr phase simulation and parameter estimation searching
            Nifg (int): the number of interferograms
            v_orig (float): the deformation rate of the arc
            h_orig (float): the topographic height error of the arc
            SNR (float): the signal phase to noise ratio of the arc based on interferograms
            step_orig (float): the initial step of searching
            std_param (float): the standard deviation of the input parameters related to the arc phase (v,h)
            param_orig (float): the  initial center of the searching parameters space
            param_name (str): the name of the searching parameters
            Num_search_min (int): the minimum number of searching prameters
            Num_search_max (int): the maximum number of searching prameters
            revisit_cycle (int): the revisit cycle of the interferograms
            Bn (float): normal baseline factor
            normal_baseline: the normal baseline of the interferograms based on revisit satellite
        """
        param = deepcopy(param_file)
        self.Nifg = param["Nifg"]
        self.param_sim = param["param_simulation"]
        self.noise_level = param["noise_level"]
        self.step_orig = param["step_orig"]
        self.std_param = param["std_param"]
        self.param_name = param["param_name"]
        self.Num_search_min = param["Num_search_min"]
        self.Num_search_max = param["Num_search_max"]
        self.revisit_cycle = param["revisit_cycle"]
        # self.normal_baseline = np.array(param_file['normal_baseline'])
        self.Bn = param["Bn"]
        # self.normal_baseline = np.array(param["normal_baseline"])
        self.normal_baseline = np.random.normal(0, self.Bn, (1, self.Nifg))
        # self.normal_baseline = (np.random.normal(0, 50, self.Nifg) + np.arange(10, 310, 10)).reshape(1, self.Nifg)
        # np.random.normal(0, 5, self.Nifg) 
        self._param = param["param_orig"]
        # self.phase_true = np.empty((30,1))
        self.break_point1 = param["break_point1"]
        self.break_point2 = param["break_point2"]

    def values(self):
        bt1, bt2, bt3 = self.BT()
        print(bt1)
        print(bt2)
        print(bt3)
        # v1, v2 = self.v_break()
        # print(v1)
        # print(v2)

    @property
    def v2ph(self):
        """compute factors of velocity to  arc phase


        time_baseline: the time baseline of the interferograms

        Returns:
            _array_: factors of velocity to  arc phase
        """
        self.k = np.arange(1, self.Nifg + 1).reshape(1, self.Nifg)
        return  (m2ph * self.revisit_cycle * self.k / 365).T
    
    def BT(self):
        k = np.arange(1, self.Nifg + 1).reshape(1, self.Nifg)
        k1 = k.copy()  # 避免引用问题
        k2 = k.copy()
        k3 = k.copy()
        # 修改 k1 和 k2 的值
        k1[0, self.break_point1:] = self.break_point1
        k2[0, :self.break_point1] = 0
        k3[0, :self.break_point2] = 0
        for i in range(self.break_point1, self.break_point2):
            k2[0, i] = k2[0, i] - self.break_point1
        for i in range(self.break_point2, self.Nifg):
            k2[0, i] = self.break_point2 - self.break_point1
        for i in range(self.break_point2, self.Nifg):
            k3[0, i] = k3[0, i] - self.break_point2
        v2ph1 = (m2ph * self.revisit_cycle * k1 / 365).T
        v2ph2 = (m2ph * self.revisit_cycle * k2 / 365).T
        v2ph3 = (m2ph * self.revisit_cycle * k3 / 365).T
        return v2ph1, v2ph2, v2ph3

    @property
    def h2ph(self):
        """compute factors of topographic height error to  arc phase

        Returns:
            array: factors of topographic height error to  arc phase2
        """

        h2ph = (m2ph * self.normal_baseline / (R * np.sin(Incidence_angle))).T
        # print("h2ph return type:", type(self.h2ph()))
        return h2ph

    def par2ph(self):
        """compute arc phase based on input parameters

        Returns:
            _array_: arc phase based on input parameters
        """
        par2ph = dict()
        par2ph["velocity"] = self.BT()
        par2ph["height"] = self.h2ph
        self._par2ph = par2ph

    @staticmethod
    def wrap_phase(phase):
        """wrap phase to [-pi,pi]

        Args:
            phase (_float_): true phase without  phase ambiguites

        Returns:
            _type_: _description_
        """
        return np.mod(phase + np.pi, 2 * np.pi) - np.pi

    @staticmethod
    def _add_gaussian_noise(Nifg, noise_level_set):
        """construct gaussian noise based on signal and SNR

        Args:
            signal (_array_): arc phase of 'Nifgs' interferograms without phase ambiguity
            SNR (_type_): the signal phase to noise ratio of the arc based on interferograms

        Returns:
            _array_: gaussian noise base on signal size and SNR
        """
        """
        :param signal: 原始信号
        :param SNR: 添加噪声的信噪比
        :return: 生成的噪声
        """
        noise_std = np.zeros((1, Nifg + 1))
        noise_level = np.zeros((Nifg + 1, 1))
        noise_level[0] = np.pi * noise_level_set / 180
        noise_std[0][0] = np.random.randn(1) * noise_level[0]

        for v in range(Nifg):
            noise_level[v + 1] = (np.pi * noise_level_set / 180) + np.random.randn(1) * (np.pi * 5 / 180)
            noise_std[0][v + 1] = np.random.randn(1) * noise_level[v + 1]
        noise_phase = np.zeros((Nifg, 1))
        for i in range(Nifg):
            noise_phase[i] = noise_std[0][i] + noise_std[0][i + 1]

        return noise_phase

    @staticmethod
    def _add_gaussian_noise1(Nifg, noise_level_set):
        noise_phase = np.random.normal(0, np.pi * noise_level_set / 180, (Nifg, 1))
        return noise_phase

    @staticmethod
    def _check_snr(signal, noise):
        """_summary_

        Args:
            signal (_array_): arc phase without phase ambiguities
            noise (_type_): _description_

        Returns:
            _float_: SNR of the arc phase
        """
        signal_power = (1 / signal.shape[0]) * np.sum(np.power(signal, 2))  # 0.5722037
        noise_power = (1 / noise.shape[0]) * np.sum(np.power(noise, 2))  # 0.90688
        SNR = 10 * np.log10(signal_power / noise_power)
        return SNR

    def simulate_arc_phase_piecewise(self):
            """Simulate observed arc phase based on input parameters.

            Returns:
                _array_: simulated arc phase
            """
            # self.par2ph()
            v2ph1, v2ph2, v2ph3 = self.BT()
            v1 = self.param_sim["velocity1"]
            v2 = self.param_sim["velocity2"]
            v3 = self.param_sim["velocity3"]
            # 根据公式计算无相位模糊的真相位
            phase_unwrap = np.zeros((self.Nifg, 1))
            self.phase_unwrap_v = v2ph1 * v1 + v2ph2 * v2 + v2ph3 * v3
            self.phase_unwrap_h = self.h2ph * self.param_sim["height"]   
            phase_unwrap = self.phase_unwrap_v + self.phase_unwrap_h
            self._phase_unwrap = phase_unwrap

            # 添加高斯噪声到相位
            noise = Periodogram_estimation._add_gaussian_noise1(self.Nifg, self.noise_level)
            phase_true = self._phase_unwrap + noise  # 添加噪声得到真相位

            # 保存带噪声的相位
            self.phase_true = phase_true
            
            self.arc_phase = Periodogram_estimation.wrap_phase(phase_true)
            self._snr_check = Periodogram_estimation._check_snr(self._phase_unwrap, noise)

    def _construct_parameter_space(self):
        """construct parameter space based on the searching boundaries and searching step
        Parameters
        ----------
            param_name (str): the name of the searching parameters ("height" or "velocity")
            Num_search_min (int): the minimum number of searching prameters
            Num_search_max (int): the maximum number of searching prameters
            step_orig (float): the searching step of the searching parameters
        Returns
        -------
            _array_: parameters searching space
        """
        param_space = dict()
        for key in self.param_name:
            param_space[key] = np.arange(-self.Num_search_min[key], self.Num_search_max[key] + 1, 1) * self.step_orig[key] + self._param[key]

        return param_space

    def _construct_searched_space(self):
        """construct searched phase space based on the searching boundaries , searching step, and searching parameters space
        Parameterss
        ----------
            searched_param (dict): the searching parameters space
            h2ph (array): factors of topographic height error to  arc phase
            v2ph (array): factors of deformation rate to  arc phase
        output
        -------
            _array_: searched phase space
        Notes
        -----
            Since we have a range of parameter v and another range of paramters h every iteration,
            we have got phase_height and phase_v whose dimension
            related to its 'number of search solution'.
            In this case , we have to get a combination of phase based on each v and h
            based on 'The multiplication principle of permutations and combinations'

            For example, we get a range of  parameter v (dimension: 1*num_search_v)
            and a range of parameter  h (dimension: 1*num_search_h)
            In one case , we can have a combination of (v,h) (dimension: num_search_v*num_search_h)

            Since we have 'Number of ifg (Nifg)' interferograms, each parmamters will have Nifg phases.
            Then , we get get a range of phase based parameter's pair (v,h)
            named φ_model (dimension: Nifg*(num_search_v*num_search_v)
            ------------------------------------------------------------------------------------------
            In our case , we can firtsly compute phase
            based on a range of paramters of Nifg interferograms
            φ_height(dimension:Nifg*num_search_h),
            φ_v(dimension:Nifg*num_search_v).

            Then we have to create a combination φ_height and φ_v in the dimension of interferograms
            φ_model (dimension: Nifg*(num_search_v*num_search_v)
            Kronecker product is introduced in our case,
            we use 'kron' to extend dimension of φ_height or φ_v to
            dimension(Nifg*(num_search_v*num_search_v))
            and then get add φ_model by adding extended φ_height and φ_v.
            ------------------------------------------------------------------------------------------
        """
        searched_phase = dict()
        # construct searched parameters space
        self.searched_param = self._construct_parameter_space()

        # construct searched phase space
        for key in self.param_name:
            if key == "velocity":
                searched_phase[key] = self.searched_param[key] * self.v2ph
            elif key == "height":
                searched_phase[key] = self.searched_param[key] * self.h2ph

        # shape searched space by kronecker product
        if len(self.param_name) <= 1:
            self._searched_space = searched_phase[self.param_name[0]]
        else:
            self._searched_space = np.kron(searched_phase["velocity"], np.ones((1, self.searched_param["height"].size))) + np.kron(
                np.ones((1, self.searched_param["velocity"].size)), searched_phase["height"]
            )
            # search_space = np.kron(search_phase1, np.ones((1, num_serach[0]))) + np.kron(np.ones((1, num_serach[1])), search_phase2)
            self._searched_phase_size = [
                self.searched_param["height"].size,
                self.searched_param["velocity"].size,
            ]

    def compute_temporal_coherence(self):
        """compute temporal coherence based on searched phase space and observed arc phase per (v,h) pair

        Parameters
        ----------
            arc_phase (array): simulated observation arc phase based on interferograms
            searched_space (array): searched phase space based on (v,h) pair

        Output
        ------
            coh_t (array): temporal coherence of the searched phase space per (v,h) pair

        """

        # resdual_phase = phase_observation - phase_model
        # temporal coherence γ=|(1/Nifgs)Σexp(j*(φ0s_obs-φ0s_modle))|
        coh_phase = self.arc_phase * np.ones((1, self._searched_space.shape[1])) - self._searched_space
        # temporal coherence
        self.coh_t = np.sum(np.exp(1j * coh_phase), axis=0, keepdims=True) / self.Nifg

    def compute_param_index(self):
        """search best coh_t of each paramters (v,h) based on several interferograms
        and get its index in the searched space

        Parameters
        ----------
            coh_t (array): temporal coherence of the searched phase space per (v,h) pair
            searched_phase_size (array): the size of searched phase space

        Output
        ------
            best_index (array): the index of the best coh_t per (v,h) pair in the searched space
        """

        best_index = np.argmax(np.abs(self.coh_t))
        if len(self.param_name) <= 1:
            self._param_index = [best_index]
        else:
            self._param_index = np.unravel_index(best_index, self._searched_phase_size, order="F")

    def compute_param(self):
        """compute the best paramters (v,h) based on the index of the best coh_t per (v,h) pair in the searched space

        Parameters
        ----------
            param_orig (dict): the intial center of searching parameters space
            param_index (array): the index of the best coh_t per (v,h) pair in the searched space
            Num_search_min (array): the minimum index of the searching parameters space
            step_orig (dict): the step of searching parameters space

        Output
        ------
            param (dict): the best paramters (v,h) based on the index of the best coh_t per (v,h) pair in the searched space

        """
        for i, key in enumerate(self.param_name):
            # self._param[key] = np.round(self._param[key] + (self._param_index[i] - self.Num_search_min[key]) * self.step_orig[key], 8)
            self._param[key]=self.searched_param[key][self._param_index[i]]

    def _periodogram_estimation(self):
        """parameter estimation based on periodogram method
        this method is based on the following steps:
            step1: construct searched space
            step2: compute temporal coherence
            step3: compute param index
            step4: compute param
        """
        self._construct_searched_space()
        self.compute_temporal_coherence()
        self.compute_param_index()
        self.compute_param()

    # # def searching_loop(self):
    # #     """searching loop based on periodogram method
    # #     we have set the maximum iteration number as 10 and step bound
    # #     as 1.0e-8 and 1.0e-4 for velocity and height respectively.
    # #     After each iteration, the step of searching space will be reduced by 10 times.
    # #     and the Num_search_min and Num_search_max will be set as 10 from the second iteration to the end.
    # #     The experiments shows that the searching loop could improve the precisionof the estimated parameters
    # #     and somtimes correct the wrong resolution.

    # #     """
    # #     count = 0
    # #     for count in range(2):
    # #         # and self.step_orig["velocity"] >= 1.0e-8 and self.step_orig["height"] >= 1.0e-4
    # #         self._periodogram_estimation()

    # #         for key in self.param_name:
    # #             self.step_orig[key] = self.step_orig[key] * 0.1
    # #             self.Num_search_min[key] = 10
    # #             self.Num_search_max[key] = 10
    # #         count += 1

    # def searching_loop(self):
    #     """searching loop based on periodogram method
    #     we have set the maximum iteration number as 10 and step bound
    #     as 1.0e-8 and 1.0e-4 for velocity and height respectively.
    #     After each iteration, the step of searching space will be reduced by 10 times.
    #     and the Num_search_min and Num_search_max will be set as 10 from the second iteration to the end.
    #     The experiments shows that the searching loop could improve the precision of the estimated parameters
    #     and sometimes correct the wrong resolution.
    #     """
    #     max_iterations = 2  # 最大迭代次数
    #     min_step_velocity = 1.0e-8  # 速度步长的最小值
    #     min_step_height = 1.0e-4  # 高度步长的最小值
    #     convergence_threshold = 1.0e-6  # 收敛阈值
    #     count = 0

    #     for iteration in range(max_iterations):
    #         # 执行一次参数估计
    #         self._periodogram_estimation()

    #         # 检查步长是否已经小于最小值
    #         if self.step_orig["velocity"] < min_step_velocity and self.step_orig["height"] < min_step_height:
    #             print("Step size has reached the minimum limit. Exiting loop.")
    #             break

    #         # 检查参数是否收敛
    #         param_change = max(abs(self._param[key] - self._previous_param[key]) for key in self.param_name)
    #         if param_change < convergence_threshold:
    #             print("Parameters have converged. Exiting loop.")
    #             break

    #         # 更新步长和搜索范围
    #         for key in self.param_name:
    #             self.step_orig[key] = self.step_orig[key] * 0.1
    #             self.Num_search_min[key] = 10
    #             self.Num_search_max[key] = 10
    #         count += 1
    #         # 保存当前参数值以便下一次迭代比较
    #         self._previous_param = self._param.copy()

    #     print("Searching loop finished after {} iterations.".format(iteration + 1))