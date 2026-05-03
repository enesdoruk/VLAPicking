import warnings
warnings.filterwarnings("ignore")

import os
import torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

from openvla import OpenVLA
import os
import cv2

from sim_env import CreateSimulation
from control_and_plan import Controller, OpenClawPlanner


class VLAPicking:
    def __init__(self, cfg):
        self.cfg = cfg
        
        self.task_id = self.cfg['task_id']
        self.max_steps = self.cfg['max_steps']

        model_name = "openvla/openvla-7b-finetuned-libero-object"
        self.openvla = OpenVLA(model_name=model_name)

        self.sim = CreateSimulation(resolution=self.cfg['resolution'],
                                    cfg=self.cfg,
                                    task_id=self.task_id,
                                    resize_size=self.cfg['resize_size'])

        self.setup_environment()

        self.controller = Controller()
    

    def setup_environment(self):
        self.task, self.task_suite = self.sim.get_task()
        self.initial_states = self.task_suite.get_task_init_states(self.task_id)
        self.env =self.sim.get_libero_env(self.task)

        if hasattr(self.openvla, 'model') and hasattr(self.openvla.model, 'norm_stats'):
            if "libero_object" not in self.openvla.model.norm_stats and "libero_object_no_noops" in self.openvla.model.norm_stats:
                self.cfg['unnorm_key'] = "libero_object_no_noops"
            else:
                self.cfg['unnorm_key'] = "libero_object"
    

    def run(self, user_prompt, planner, episode_idx=0):
        print(f"User Instruction: {user_prompt}")
        plan = planner.generate_plan(user_prompt)
        print(f"Generated Plan: {plan}")

        self.env.reset()
        obs = self.env.set_init_state(self.initial_states[episode_idx])
        
        if self.cfg['save_video']:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_filename = f"VLAPicking_{self.task_id}.mp4"
            out = cv2.VideoWriter(video_filename, fourcc, 10.0, (self.cfg['resolution'], self.cfg['resolution']))
            print(f"Recording video to {video_filename}...")

        t = 0
        for sub_task_idx, current_prompt in enumerate(plan):            
            sub_task_step = 0
            while sub_task_step < self.cfg['steps_per_subtask'] and t < self.max_steps:
                if t < self.cfg['num_steps_wait']:
                    obs, _, done, _ = self.env.step(self.controller.get_libero_dummy_action())
                    t += 1
                    continue

                observation, img = self.sim.process_observation(obs, self.controller)
                
                action = self.openvla.get_action(
                    observation=observation,
                    prompt=current_prompt, 
                    unnorm_key=self.cfg['unnorm_key']
                )
                            
                action = self.controller.normalize_gripper_action(action, binarize=True)
                action = self.controller.invert_gripper_action(action)

                action_text = self._action_to_text(action.tolist() if hasattr(action, 'tolist') else action)

                img_cv = cv2.resize(img, (self.cfg['resolution'],  self.cfg['resolution']))

                cv2.putText(
                img=img_cv, 
                text=f"Action: {action_text}", 
                org=(10, 30), 
                fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                fontScale=0.6, 
                color=(0, 255, 0),
                thickness=1, 
                lineType=cv2.LINE_AA
                )
                
                cv2.putText(
                    img=img_cv, 
                    text=f"Step: {t}", 
                    org=(10, self.cfg['resolution'] - 20), 
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                    fontScale=0.5, 
                    color=(255, 255, 255), 
                    thickness=1, 
                    lineType=cv2.LINE_AA
                )
                
                obs, _, done, _ = self.env.step(action.tolist())
                
                if self.cfg['save_video']:
                    out.write(img_cv)
                
                cv2.imshow("VLAPicking Visualization", img_cv)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Visualization interrupted by user.")
                    break

                sub_task_step += 1
                t += 1
                if done:
                    print("Task completed successfully!")
                    cv2.destroyAllWindows()
                    if self.cfg['save_video']:
                        out.release()
                    return

        print("Finished executing all sub-tasks.")
        cv2.destroyAllWindows()
        if self.cfg['save_video']:
            out.release()

    def _action_to_text(self, action):
        texts = []
        threshold = 0.015  

        dx, dy, dz = action[0], action[1], action[2]

        if dx > threshold: texts.append("Forward")
        elif dx < -threshold: texts.append("Backward")

        if dy > threshold: texts.append("Left")
        elif dy < -threshold: texts.append("Right")

        if dz > threshold: texts.append("Up")
        elif dz < -threshold: texts.append("Down")

        dr, dp, dyaw = action[3], action[4], action[5]
        if abs(dr) > threshold or abs(dp) > threshold or abs(dyaw) > threshold:
            texts.append("Rotating")

        gripper_val = action[6]
        if gripper_val > 0.5: 
            texts.append("Close Gripper")
        else:
            texts.append("Open Gripper")

        return " + ".join(texts)
            


if __name__ == "__main__":
    cfg = {"model_family": "openvla",                   
                    "load_in_8bit": False,                       
                    "load_in_4bit": False,                       
                    "task_suite_name": "libero_object",          
                    "num_steps_wait": 20,                       
                    "num_trials_per_task": 50,                    
                    "seed": 7,
                    "resolution": 512,
                    "resize_size":1024,
                    "max_steps":800,
                    "task_id":2,
                    "steps_per_subtask": 300,
                    "save_video": True
                    }
    
    user_instruction = "pick the salad dressing and put it in the basket"
    planner = OpenClawPlanner() 
    vla = VLAPicking(cfg)
    vla.run(user_instruction, planner)
