import torch
import torch.nn as nn

class ModelParser:
    """
    A reusable, recursive parser for deep inspection of model architectures.
    Categorizes components into Attention, MLP, LayerNorm, and more.
    """
    def __init__(self):
        # Heuristics for categorizing layers across different architectures
        self.categories = {
            "Attention": ["attn", "attention", "self_attn", "query", "key", "value"],
            "MLP": ["mlp", "feed_forward", "c_fc", "c_proj", "up_proj", "down_proj"],
            "LayerNorm": ["ln", "layer_norm", "norm", "rms_norm"],
            "Embedding": ["wte", "wpe", "embed", "embedding"]
        }

    def _get_category(self, name, module_type):
        n_low, t_low = name.lower(), module_type.lower()
        for cat, keywords in self.categories.items():
            if any(k in n_low or k in t_low for k in keywords):
                return cat
        return "Other"

    def parse(self, model: nn.Module) -> dict:
        """
        Parses model into a hierarchical dictionary with parameter counts.
        """
        def get_hierarchy(module, name="root"):
            children = list(module.named_children())
            params_local = sum(p.numel() for p in module.parameters(recurse=False))
            params_total = sum(p.numel() for p in module.parameters())
            
            node = {
                "name": name,
                "type": module.__class__.__name__,
                "category": self._get_category(name, module.__class__.__name__),
                "params": params_local,
                "total_params_recursive": params_total
            }
            if children:
                node["children"] = [get_hierarchy(child, child_name) for child_name, child in children]
            return node

        # Global stats
        total_parameters = sum(p.numel() for p in model.parameters())
        trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Module insight summary
        insights = {cat: 0 for cat in self.categories}
        insights["Other"] = 0
        for name, module in model.named_modules():
            if name != "":
                cat = self._get_category(name, module.__class__.__name__)
                insights[cat] += 1

        return {
            "summary": str(model),
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "insights": insights,
            "hierarchy": get_hierarchy(model)
        }

    def print_tree(self, node, indent=0, max_depth=3):
        """
        Provides a 'document tree' style visualization of the model.
        """
        if indent > max_depth:
            return
        prefix = "  " * indent + "└── " if indent > 0 else ""
        cat_info = f" [{node['category']}]" if node['category'] != "Other" else ""
        print(f"{prefix}{node['name']}{cat_info} ({node['type']}) - {node['total_params_recursive']:,} weights")
        
        if "children" in node:
            for child in node["children"]:
                self.print_tree(child, indent + 1, max_depth)
