import mujoco
from run_windows_mujoco import MODEL_PATH

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
print(model.nq, model.nv)
