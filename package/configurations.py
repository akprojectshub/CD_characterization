from pathlib import Path
###################################################################
# DEFAULT DIRECTORIES
###################################################################

# A default input folder
#DEFAULT_INPUT_DIR = Path("input")
DEFAULT_INPUT_DIR = Path("evaluation_paper", "data_collection", "datasets_evaluation")

#DEFAULT_OUTPUT_DIR = Path("output")

###################################################################
# HYPER-PARAMETERS
###################################################################
# STEP 1: Change point detection
STEP1 = {'method': 'process_graphs', # 'emd', 'prodrift', 'zheng', 'bose_j', 'process_graphs', 'lcdd', 'adwin_j'
         'normalization': 'case_based'}
         #'window_size': 150}

# STEP 2: Change type classification
CONSTANT_ALPHA = 3
# TODO: remove the following parameters
PAR_NOISE = 0

# STEP 3: Change interrelation analysis
SIMILARITY = 'cosine'
INCREMENTAL_DRIFT_PAR = 80
RECURRING_DRIFT_PAR = 95

# Axillary
APPROACH_STEPS = '1_2_3' #1_2_3



###################################################################
###################################################################
###################################################################
###################################################################
###################################################################
###################################################################

# A default directory for interim calculation
DEFAULT_INTERIM_CALC_DIR = Path("data")

CP_DETECTION_APPROACH = 'EMD'
ADD_NOISE_TRACE = 0
ADD_NOISE_EVENT = 0

###################################################################
# DEFAULT FILE NAME WITH CHANGE MOMENTS
###################################################################
###################################################################
# GLOBAL VARIABLES
###################################################################
SAVE_BEHAVIORAL_REPRESENTATION = False
USE_SAVED_BEHAVIORAL_REPRESENTATION = False

###################################################################
# WIP (to be removed)
###################################################################
EVALUATION_INFO = None
# Default input folder for the information about change moments and drift info
# Noise detection parameters (% of the total frequencies in two windows, i.e. out of 200%)

###################################################################
CONSTANT_UPPER = 0
CONSTANT_LOWER = 0
