# Example config: Rydberg model, 3 qubits, CCZ gate, Lie iLQR, N = 13 (T = 12 time steps), with all settings
# written out; the values are the defaults of src/settings.py (as in the paper run 97295). Change values and run
# without BO (25 seeds 16, 32, ..., 400 of bo_none_ns25), from the repo root:
#   python main.py -b bo_none_ns25 -c example_ryd_ccz_g --skip-bo -r 1
# results: results/ryd/3q2l/ccz/ryd/bo_none_ns25/g/1/ (the run ID -r names the folder)
CONFIG = {   'SOLVER': {   'N': 13,
                  'max_iter': 50,
                  'time_direction': 'backward',
                  'max_iter_inverse': 10,
                  'max_iter_linesearch': 10,
                  'break_infid': 1e-09,
                  'rho_schedule': 'nielsen',
                  'state_regu': False,
                  'rho_init': 'lm',
                  'riccati_frame': True,
                  'verbose': 1},
    'MODEL': {   'dt': 1.0,
                 'rabi0': 0.318309886183791,
                 'alpha0': 0.0,
                 'name': 'quantum_g',
                 'model_type': 'ryd'},
    'INIT': {'u_type': 'rnd_id', 'u_0': 2.0, 'x_0': 'identity'},
    'COST': {   'name': 'quadratic_g',
                'Qu_r': 0.0001,
                'Qx_r': 0.0,
                'Qx_f': 100000000000.0,
                'Gu_r': 0.0,
                'Gx_f': 'ccz'},
    'SAVE': {'path': './results/ryd/', 'run_name': 'g'}}
