from pathlib import Path
###################################################################
# DEFAULT DIRECTORIES
###################################################################

# A default input folder
#DEFAULT_INPUT_DIR = Path("input")
DEFAULT_INPUT_DIR = Path("evaluation_paper", "data_collection", "datasets_evaluation")
DEFAULT_OUTPUT_DIR = Path("output")

###################################################################
# HYPER-PARAMETERS
###################################################################
# STEP 1: Change point detection
# all options for Step 1: emd', 'prodrift', 'zheng', 'bose_j', 'process_graphs', 'lcdd', 'adwin_j'
STEP1 = {'method': 'process_graphs',
         'normalization': 'case_based'}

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



