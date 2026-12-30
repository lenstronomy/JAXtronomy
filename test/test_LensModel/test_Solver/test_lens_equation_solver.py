__author__ = "sibirrer"

import numpy as np
import numpy.testing as npt
import pytest
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.LensModel.Solver.lens_equation_solver import (
    LensEquationSolver as LensEquationSolver_ref,
)
from jaxtronomy.LensModel.Solver.lens_equation_solver import (
    LensEquationSolver,
    analytical_lens_model_support,
)
from lenstronomy.LensModel.lens_model import LensModel as LensModel_ref
from jaxtronomy.LensModel.lens_model import LensModel

# NOTE: The jaxtronomy solver sometimes finds more solutions than the
#       lenstronomy solver for min_distance >= 0.05, not sure why


class TestLensEquationSolver(object):
    def setup_method(self):
        """

        :return:
        """
        pass

    def test_epl(self):
        lens_model_list = ["EPL"]
        lensModel = LensModel(lens_model_list)
        lensModel_ref = LensModel_ref(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        lensEquationSolver_ref = LensEquationSolver_ref(lensModel_ref)
        min_distance = 0.04
        search_window = 2.5
        gamma = 1.9
        kwargs_epl = {
            "theta_E": 1.0,
            "gamma": gamma,
            "e1": 0.2,
            "e2": -0.03,
            "center_x": 0.1,
            "center_y": -0.1,
        }

        kwargs_lens_list = [kwargs_epl]

        sourcePos_x = -0.13
        sourcePos_y = 0.15
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
            initial_guess_cut=True,
            magnification_limit=0.01,
            verbose=True,
        )
        x_pos_ref, y_pos_ref = lensEquationSolver_ref.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
            initial_guess_cut=True,
            magnification_limit=0.01,
        )
        npt.assert_array_almost_equal(x_pos, x_pos_ref, decimal=8)
        npt.assert_array_almost_equal(y_pos, y_pos_ref, decimal=8)

        x_pos, y_pos = lensEquationSolver.find_bright_image(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            numImages=4,
            min_distance=min_distance,
            search_window=search_window,
            num_iter_max=100,
        )
        x_pos_ref, y_pos_ref = lensEquationSolver_ref.find_bright_image(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            numImages=4,
            min_distance=min_distance,
            search_window=search_window,
            num_iter_max=100,
        )
        npt.assert_array_almost_equal(x_pos, x_pos_ref, decimal=8)
        npt.assert_array_almost_equal(y_pos, y_pos_ref, decimal=8)

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            min_distance=min_distance,
            search_window=0.08,
            precision_limit=10 ** (-10),
            num_iter_max=100,
            initial_guess_cut=True,
            magnification_limit=0.01,
            verbose=True,
        )
        assert x_pos.size == 0 and y_pos.size == 0

    def test_epl_analytical_solver(self):
        lens_model_list = ["EPL", "SHEAR"]
        lensModel = LensModel(lens_model_list)
        lensModel_ref = LensModel_ref(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        lensEquationSolver_ref = LensEquationSolver_ref(lensModel_ref)
        sourcePos_x = -0.11
        sourcePos_y = 0.21

        min_distance = 0.01
        search_window = 5
        gamma = 1.9
        kwargs_epl = {
            "theta_E": 1.0,
            "gamma": gamma,
            "e1": 0.2,
            "e2": -0.03,
            "center_x": 0.1,
            "center_y": -0.1,
        }

        gamma1, gamma2 = 0.1, 0.2
        kwargs_shear = {"gamma1": gamma1, "gamma2": gamma2}
        kwargs_lens_list = [kwargs_epl, kwargs_shear]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
            initial_guess_cut=True,
            magnification_limit=0.01,
            solver="analytical",
        )
        x_pos_ref, y_pos_ref = lensEquationSolver_ref.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
            initial_guess_cut=True,
            magnification_limit=0.01,
            solver="analytical",
        )
        npt.assert_array_almost_equal(x_pos, x_pos_ref, decimal=8)
        npt.assert_array_almost_equal(y_pos, y_pos_ref, decimal=8)

        lens_model_list = ["EPL", "SHEAR", "CONVERGENCE"]
        lensModel = LensModel(lens_model_list)
        lensModel_ref = LensModel_ref(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        lensEquationSolver_ref = LensEquationSolver_ref(lensModel_ref)
        kwargs_convergence = {"kappa": 0.1}
        kwargs_lens_list = [kwargs_epl, kwargs_shear, kwargs_convergence]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            magnification_limit=0.01,
            solver="analytical",
        )
        x_pos_ref, y_pos_ref = lensEquationSolver_ref.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens_list,
            magnification_limit=0.01,
            solver="analytical",
        )
        npt.assert_array_almost_equal(x_pos, x_pos_ref, decimal=8)
        npt.assert_array_almost_equal(y_pos, y_pos_ref, decimal=8)

        assert analytical_lens_model_support(lens_model_list)

    def test_pjaffe(self):
        lens_model_list = ["PJAFFE"]
        lensModel = LensModel(lens_model_list)
        lensModel_ref = LensModel_ref(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        lensEquationSolver_ref = LensEquationSolver_ref(lensModel_ref)
        sourcePos_x = 0.17
        sourcePos_y = -0.28
        min_distance = 0.01
        search_window = 10
        kwargs_lens = [
            {"sigma0": 1.0, "Ra": 0.5, "Rs": 0.8, "center_x": -0.32, "center_y": 0.17}
        ]
        assert analytical_lens_model_support(lens_model_list) == False
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
        )
        x_pos_ref, y_pos_ref = lensEquationSolver_ref.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=100,
        )
        npt.assert_array_almost_equal(x_pos, x_pos_ref, decimal=8)
        npt.assert_array_almost_equal(y_pos, y_pos_ref, decimal=8)

        npt.assert_raises(
            ValueError,
            lensEquationSolver.image_position_from_source,
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            magnification_limit=0.01,
            solver="analytical",
        )

    def test_deflectors_at_different_redshifts(self):
        # f_xy and f_yx differ when the deflectors are in different planes
        lens_model = LensModel(
            ["SIS", "SIS"],
            lens_redshift_list=[0.5, 1.0],
            z_source=1.5,
            multi_plane=True,
            cosmo=FlatLambdaCDM(H0=70, Om0=0.6),
        )
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0, "center_y": 0},
            {"theta_E": 0.3, "center_x": 0.2, "center_y": 0},
        ]
        x_source, y_source = 0.103, 0.047

        x_image, y_image = LensEquationSolver(lens_model).image_position_from_source(
            x_source, y_source, kwargs_lens
        )

        # roots of the lens equation found with scipy.optimize.fsolve
        order = np.argsort(x_image)
        npt.assert_allclose(x_image[order], [0.10967, 0.55173, 0.79099], atol=1e-4)
        npt.assert_allclose(y_image[order], [1.33404, -1.15479, -0.12583], atol=1e-4)
        beta_x, beta_y = lens_model.ray_shooting(x_image, y_image, kwargs_lens)
        npt.assert_allclose(beta_x, x_source, atol=1e-8)
        npt.assert_allclose(beta_y, y_source, atol=1e-8)


if __name__ == "__main__":
    pytest.main()
