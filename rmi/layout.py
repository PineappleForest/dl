"""Constants shared by all modules: feature columns of the processed data and the joint / sensor
conventions of TransPose. The TransPose values are mirrored here so that the models can be built
without importing the repository; rmi.tp_bridge checks them against the cloned repo at run time.
"""

N_IMU = 72        # 6 x acceleration (3) + 6 x orientation (3x3), root-normalised (TransPose input)
N_LEAF = 15       # 5 leaf joints x 3
N_FULL = 69       # 23 joints x 3
N_POSE = 90       # 15 joints x 6D rotation

# columns of the per-frame feature matrix written by rmi.preprocess
IMU = slice(0, 72)
JOINT = slice(72, 141)       # joints 1..23, root-relative, in the root frame
POSE = slice(141, 231)       # 6D global rotation (relative to the root) of the reduced joint set
CONTACT = slice(231, 233)    # left / right foot-ground contact label
VEL = slice(233, 236)        # root velocity in the root frame, divided by VEL_SCALE
FEAT_DIM = 236

# TransPose config.py
LEAF_JOINTS = [7, 8, 12, 20, 21]
REDUCED_JOINTS = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]
IGNORED_JOINTS = [0, 7, 8, 10, 11, 20, 21, 22, 23]
LEAF_IN_FULL = [j - 1 for j in LEAF_JOINTS]      # leaf joints inside the 23-joint "full" vector
ACC_SCALE = 30
VEL_SCALE = 3
SIP_JOINTS = [1, 2, 16, 17]                      # hips and shoulders (joint mask of TransPose's evaluate.py)

# TransPose preprocess.py: where the six virtual IMUs sit (order of the IMU channels)
VI_MASK = [1961, 5424, 1176, 4662, 411, 3021]    # mesh vertices used for accelerations
JI_MASK = [18, 19, 4, 5, 15, 0]                  # joints whose global rotation is the sensor orientation
SENSOR_NAMES = ['left forearm', 'right forearm', 'left shank', 'right shank', 'head', 'pelvis']
N_SENSORS = 6

# sensor that owns each of the 72 input features (18 acceleration values, then 54 orientation values)
SENSOR_OF_FEATURE = [s for s in range(6) for _ in range(3)] + [s for s in range(6) for _ in range(9)]

# SMPL kinematic tree (parent of each of the 24 joints)
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]

BACKBONES = ('transpose', 'transformer', 'lstm')
BACKBONE_LABELS = {'transpose': 'TransPose', 'transformer': 'Transformer', 'lstm': 'LSTM'}
REPO_METRICS = ['SIP Error (deg)', 'Angular Error (deg)', 'Positional Error (cm)', 'Mesh Error (cm)',
                'Jitter Error (100m/s^3)']
