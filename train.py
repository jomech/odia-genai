import torch
from datasets import load_dataset
from transformers import (
    AutoProcessor, 
    Qwen2VLForConditionalGeneration, 
    TrainingArguments, 
    Trainer
)
from peft import LoraConfig, get_peft_model

# 1. Load the Dataset
# The dataset is loaded directly from the Hugging Face hub.
dataset = load_dataset("shantipriya/odia-ocr-merged", split="train")

# For testing the script quickly, you might want to select a subset:
# dataset = dataset.select(range(1000))

# 2. Load Processor and Model
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)

# Loading the model in bfloat16 to save GPU memory
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# 3. Apply LoRA Configuration
# This targets the attention projections (q_proj, v_proj) for efficient fine-tuning.
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 4. Create a Custom Data Collator
# This converts the raw PIL images and strings into model-ready tensors on the fly
def collate_fn(examples):
    texts = []
    images = []
    
    for example in examples:
        # Format the prompt into the standard Qwen-VL chat structure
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
        
        # Apply the chat template defined in the processor
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
        images.append(example["image"])
        
    # Process the batch into PyTorch tensors
    batch = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    )
    
    # In Causal LM training, the labels are the same as input_ids
    batch["labels"] = batch["input_ids"].clone()
    
    # Optional: Mask the user prompt in the labels so loss is only calculated on the Odia response
    # For a minimalistic setup, Qwen's internal loss function often handles standard padding automatically.
    
    return batch

# 5. Define Training Arguments
# These hyperparameters are configured for a balanced run with a cosine learning rate scheduler.
training_args = TrainingArguments(
    output_dir="./qwen-odia-ocr-finetuned",
    learning_rate=1e-4,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=500,
    warmup_steps=50,
    lr_scheduler_type="cosine",
    save_steps=50,
    logging_steps=10,
    fp16=True, # Use mixed precision for faster training
    remove_unused_columns=False # Crucial for Vision-Language models so the 'image' column isn't dropped
)

# 6. Initialize Trainer and Start Training
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=collate_fn
)

# Disable caching during training to save memory
model.config.use_cache = False 

print("Starting training...")
trainer.train()

# 7. Save the final LoRA weights
trainer.model.save_pretrained("./qwen-odia-ocr-finetuned/final_lora")