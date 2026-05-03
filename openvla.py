from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch
from transformers import BitsAndBytesConfig

class OpenVLA:
    def __init__(self, model_name="openvla/openvla-7b-finetuned-libero-object", device="cuda:0"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )

        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            quantization_config=quantization_config, 
            device_map='auto'
        )
    
    def get_action(self, observation, prompt, unnorm_key):
        image = Image.fromarray(observation["full_image"])
        image = image.convert("RGB")

        prompt = f"In: What action should the robot take to {prompt.lower()}?\nOut:"

        inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)

        action = self.model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
        return action
    