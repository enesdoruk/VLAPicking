import math
import numpy as np
import json
import requests
        

class Controller:
    def __init__(self):
        pass

    def get_libero_dummy_action(self):
        return [0, 0, 0, 0, 0, 0, -1]

    def normalize_gripper_action(self, action, binarize=True):
        orig_low, orig_high = 0.0, 1.0
        action[..., -1] = 2 * (action[..., -1] - orig_low) / (orig_high - orig_low) - 1
        if binarize:
            action[..., -1] = np.sign(action[..., -1])
        return action

    def invert_gripper_action(self, action):
        action[..., -1] = action[..., -1] * -1.0
        return action


    def quat2axisangle(self, quat):
        if quat[3] > 1.0:
            quat[3] = 1.0
        elif quat[3] < -1.0:
            quat[3] = -1.0

        den = np.sqrt(1.0 - quat[3] * quat[3])
        if math.isclose(den, 0.0):
            return np.zeros(3)

        return (quat[:3] * 2.0 * math.acos(quat[3])) / den
    



class OpenClawPlanner:
    def __init__(self):
        self.api_url = "http://localhost:11434/api/generate"
        self.model = "qwen2.5:1.5b" 

    def generate_plan(self, user_instruction):
        system_prompt = """
        You are a high-level robotic orchestrator for a Vision-Language-Action (VLA) model.
        Break down the user's task into a sequence of simple, primitive instructions.
        
        CRITICAL RULES:
        1. Use the EXACT names of objects provided by the user (do not shorten "salad dressing" to "salad").
        2. NEVER use brackets [] or placeholders in your output.
        3. Output ONLY a flat JSON array of strings. Do not output a dictionary.

        ALLOWED ACTION PRIMITIVES:
        - "move the gripper to the {object}"
        - "close the gripper"
        - "lift the {object}"
        - "move to the {target location}"
        - "open the gripper"

        EXAMPLE 1:
        User: "pick up the red apple and put it in the wooden bowl"
        Output: ["move the gripper to the red apple", "close the gripper", "lift the red apple", "move to the wooden bowl", "open the gripper"]

        EXAMPLE 2:
        User: "grab the milk carton and place it on the stove"
        Output: ["move the gripper to the milk carton", "close the gripper", "lift the milk carton", "move to the stove", "open the gripper"]
        """
        
        payload = {
            "model": self.model,
            "prompt": f"{system_prompt}\nCommand: {user_instruction}",
            "stream": False,
            "format": "json"
        }
        
        print(f"Asking local {self.model} for a plan...")
        response = requests.post(self.api_url, json=payload)
        response.raise_for_status()
        
        result_text = response.json()['response']
        plan = json.loads(result_text)
        return plan