import os
from LIBERO.libero.libero.envs import OffScreenRenderEnv
from LIBERO.libero.libero import benchmark, get_libero_path
import io
from PIL import Image
import numpy as np

class CreateSimulation:
    def __init__(self,
                 resolution,
                 cfg,
                 task_id,
                 resize_size,
                 ):
        
        self.resolution = resolution
        self.cfg = cfg 
        self.task_id = task_id
        self.resize_size = resize_size


    def get_libero_env(self, task):
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        env_args = {
            "bddl_file_name": task_bddl_file, 
            "camera_heights": self.resolution, 
            "camera_widths": self.resolution,   
        }
        
        env = OffScreenRenderEnv(**env_args)
        env.seed(0) 
        return env

    def get_task(self):
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[self.cfg['task_suite_name']]()
        task = task_suite.get_task(self.task_id)
        return task, task_suite

    def get_libero_image(self, obs):
        resize_size = (self.resize_size, self.resize_size)
        img = obs["agentview_image"]

        img = img[::-1, ::-1]  

        pil_size = (resize_size[1], resize_size[0]) 
        pil_img = Image.fromarray(img)

        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=95) 
        buffer.seek(0)
        pil_img = Image.open(buffer)

        pil_img = pil_img.resize(pil_size, resample=Image.LANCZOS)
        img = np.array(pil_img)

        return img
    
    def process_observation(self, obs, controller):
        img = self.get_libero_image(obs)
        
        observation = {
            "full_image": img,
            "state": np.concatenate(
                (
                    obs["robot0_eef_pos"], 
                    controller.quat2axisangle(obs["robot0_eef_quat"]), 
                    obs["robot0_gripper_qpos"]
                )
            ),
        }
        
        return observation, img
