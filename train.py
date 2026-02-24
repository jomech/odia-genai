import torch
from datasets import load_dataset
from transformers import (
    AutoProcessor, 
    Qwen2VLForConditionalGeneration, 
    TrainingArguments, 
    Trainer
)
from peft import LoraConfig, get_peft_model

# ==========================================
# 1. Dataset Preparation
# ==========================================
print("Loading and shuffling dataset...")
dataset = load_dataset("shantipriya/odia-ocr-merged", split="train")
dataset = dataset.shuffle(seed=42) # Prevents identical data types from clustering

# ==========================================
# 2. Model & Processor Initialization
# ==========================================
print("Loading model and processor...")
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)

# Load model in bfloat16 to prevent fp16 overflow issues during VLM training
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto" # Automatically distributes across available cloud GPUs
)

# ==========================================
# 3. LoRA Configuration
# ==========================================
# Expanded target modules for better adaptation to the Odia script
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], 
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# ==========================================
# 4. Custom Data Collator (Masking Logic)
# ==========================================
# ==========================================
# 4. Custom Data Collator (Robust Exact-Token Masking)
# ==========================================
def collate_fn(examples):
    texts = []
    images = []
    
    # 1. Format inputs using the processor's chat template
    for example in examples:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract the Odia text from this image."}
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": example["text"]}]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
        images.append(example["image"])
        
    # 2. Process everything into tensors
    batch = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    labels = batch["input_ids"].clone()
    
    # 3. Apply Robust Masking
    for i, example in enumerate(examples):
        # Mask standard text padding tokens
        labels[i, labels[i] == processor.tokenizer.pad_token_id] = -100
        
        # Mask dynamic image padding tokens (Qwen-VL specific)
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if image_token_id is not None:
            labels[i, labels[i] == image_token_id] = -100
            
        # --- THE BULLETPROOF MASKING LOGIC ---
        # Tokenize the ground-truth Odia text entirely on its own
        target_tokens = processor.tokenizer(example["text"], add_special_tokens=False)["input_ids"]
        target_len = len(target_tokens)
        
        labels_list = labels[i].tolist()
        match_idx = -1
        
        # Search backwards through the tensor to find the exact sequence of target tokens.
        # We search backwards because the target text is always at the end of the sequence.
        for j in range(len(labels_list) - target_len, -1, -1):
            if labels_list[j : j + target_len] == target_tokens:
                match_idx = j
                break
                
        if match_idx != -1:
            # Mask EVERYTHING before the exact moment the Odia text begins
            labels[i, :match_idx] = -100
        else:
            # Fallback: If for some reason the BPE tokenizer merged a template boundary 
            # with the Odia text (highly unlikely across different scripts), mask the whole 
            # row to prevent the model from learning garbage.
            labels[i, :] = -100
            
    batch["labels"] = labels
    return batch

# ==========================================
# 5. High-Compute Training Arguments
# ==========================================
training_args = TrainingArguments(
    output_dir="./qwen-odia-ocr-finetuned",
    learning_rate=5e-5,          
    
    # Scaled up for cloud compute (Adjust per_device_train_batch_size based on VRAM, e.g., 8 for A100)
    per_device_train_batch_size=8, 
    gradient_accumulation_steps=2, # Effective batch size = 16
    
    num_train_epochs=3,          # Full passes over the 58.7k dataset
    warmup_ratio=0.05,           # 5% of total steps used for warmup
    lr_scheduler_type="cosine",
    
    gradient_checkpointing=True, # Keeps VRAM usage highly efficient
    save_strategy="epoch",       # Save checkpoints after every full pass
    logging_steps=50,
    
    bf16=True,                   # Hardware-accelerated mixed precision for Ampere/Hopper GPUs
    fp16=False,                  
    remove_unused_columns=False, # Mandatory for VLMs to keep the image data
    dataloader_num_workers=4     # Maximize CPU usage for image loading in the cloud
)

# ==========================================
# 6. Initialize and Train
# ==========================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=collate_fn
)

model.config.use_cache = False 
model.enable_input_require_grads() # Required for gradient checkpointing with LoRA

print("Starting high-compute OCR fine-tuning...")
trainer.train()

# ==========================================
# 7. Save Final Artifacts
# ==========================================
print("Saving final model adapters and processor...")
trainer.model.save_pretrained("./qwen-odia-ocr-finetuned/final_lora")
processor.save_pretrained("./qwen-odia-ocr-finetuned/final_lora")
print("Training complete!")