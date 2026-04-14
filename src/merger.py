import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

class ModelMerger:
    """
    Utility for model composition, including LoRA merging and weight averaging.
    """
    def __init__(self):
        pass

    def merge_lora(self, base_model, adapter_model_path):
        """
        Composition via LoRA: Merges learned adapter weights back into the base model.
        """
        print(f"Initializing PeftModel from {adapter_model_path}...")
        model = PeftModel.from_pretrained(base_model, adapter_model_path)
        
        print("Merging adapter weights into base model layers...")
        merged_model = model.merge_and_unload()
        print("Merge successful. Base model weights updated.")
        
        return merged_model

    def weight_averaging(self, model_a, model_b, alpha=0.5):
        """
        Composition via Weight Averaging: Linearly interpolates between two models.
        """
        state_dict_a = model_a.state_dict()
        state_dict_b = model_b.state_dict()
        
        new_state_dict = {}
        for key in state_dict_a.keys():
            if key in state_dict_b:
                new_state_dict[key] = (1 - alpha) * state_dict_a[key] + alpha * state_dict_b[key]
            else:
                new_state_dict[key] = state_dict_a[key]
        
        model_a.load_state_dict(new_state_dict)
        return model_a
