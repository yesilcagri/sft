from datasets import load_dataset
from datasets import Dataset
from datasets import concatenate_datasets
import os

def build_chat_format(example):
    instruction = example["instruction"]
    inp = example.get("input", "").strip()
    output = example["output"].strip()

    # User message construction: instruction + optional input
    if inp:
        user_msg = f"{instruction}\n\nInput:\n{inp}"
    else:
        user_msg = instruction

    return {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": output},
        ]
    }


# Extract all data, reorder, and create new dataset
def reorder_messages(dataset):
    data = {'messages': []}

    for example in dataset:
        reordered_messages = [
            {'content': msg['content'], 'role': msg['role'] }
            for msg in example['messages']
        ]
        data['messages'].append(reordered_messages)

    data["length"] = dataset["length"]
    data["dataset_name"] = dataset["dataset_name"]
    return data

def print_statistics(merged_train, merged_test):

    alpaca_train = merged_train.filter(lambda example: example["dataset_name"] == "alpaca")
    alpaca_test = merged_test.filter(lambda example: example["dataset_name"] == "alpaca")

    tulu_train = merged_train.filter(lambda example: example["dataset_name"] == "flan_v2")
    tulu_test = merged_test.filter(lambda example: example["dataset_name"] == "flan_v2")

    ultra_train = merged_train.filter(lambda example: example["dataset_name"] == "ultrachat")
    ultra_test = merged_test.filter(lambda example: example["dataset_name"] == "ultrachat")

    print("dataset\t\ttrain count\ttest count")
    print(f"alpaca\t\t{alpaca_train.num_rows}\t\t{alpaca_test.num_rows}")
    print(f"tulu\t\t{tulu_train.num_rows}\t\t{tulu_test.num_rows}")
    print(f"ultra\t\t{ultra_train.num_rows}\t\t{ultra_test.num_rows}")
    

    alpaca_len = alpaca_train["length"]
    tulu_len = tulu_train["length"]
    ultra_len = ultra_train["length"]
    
    print("-"*20)
    print("dataset\tmin\tmax\tmean")
    print(f"Alphaca\t{min(alpaca_len)}\t{max(alpaca_len)}\t{sum(alpaca_len) / len(alpaca_len)}")  # min, max, average
    print(f"Tulu\t{min(tulu_len)}\t{max(tulu_len)}\t{sum(tulu_len) / len(tulu_len)}")  # min, max, average
    print(f"Ultra\tf{min(ultra_len)}\t{max(ultra_len)}\t{sum(ultra_len) / len(ultra_len)}")  # min, max, average

    print("-"*20)
    print("Merged train dataset size:", merged_train.num_rows)
    print("Merged test dataset size:", merged_test.num_rows)


def create_train_test_split(dataset, dataset_name, train_size=5000, test_size=2000, seed=42):
    # Compute total character length of conversation
    def get_char_len(example):
        total_len = sum(len(m["content"]) for m in example["messages"])
        return {"length": total_len}

    dataset = dataset.map(get_char_len)

    # Filter length < 3000
    dataset = dataset.filter(lambda x: x["length"] < 3000)

    # Shuffle
    dataset = dataset.shuffle(seed=seed)

    # Select only necessary columns
    dataset = dataset.select_columns(["messages", "length"])

    # Add dataset name
    dataset = dataset.map(lambda x: {"dataset_name": dataset_name})

    # Split
    train_dataset = dataset.select(range(train_size))
    test_dataset = dataset.select(range(train_size, train_size + test_size))

    return train_dataset, test_dataset

def remove_last_assistant(data):
    references = []
    for instance in data:
        # find the index of the last assistant response 
        last_assistant_index = None

        for i, message in enumerate(instance):
            if message['role'] == 'assistant':
                last_assistant_index = i
        if last_assistant_index is not None:
            references.append(instance[last_assistant_index]["content"])
            del instance[last_assistant_index]
    return data, references

def load_train_test_dataset(train_path, test_path):

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        alpaca_dataset = load_dataset("tatsu-lab/alpaca")
        alpaca_dataset = alpaca_dataset.map(build_chat_format)


        tulu_dataset = load_dataset("allenai/tulu-v2-sft-mixture")
        tulu_dataset = tulu_dataset["train"].filter(lambda x: x["dataset"] == "flan_v2") # Filter only flan_v2 dataset

        # Load ultrachat dataset
        ultrachat_dataset = load_dataset("HuggingFaceH4/ultrachat_200k")

        train_alpaca, test_alpaca = create_train_test_split(alpaca_dataset["train"], dataset_name="alpaca")
        train_tulu, test_tulu = create_train_test_split(tulu_dataset, dataset_name="flan_v2")
        train_ultra, test_ultra = create_train_test_split(ultrachat_dataset["train_sft"], dataset_name="ultrachat")
        
        train_tulu = Dataset.from_dict(reorder_messages(train_tulu))
        test_tulu = Dataset.from_dict(reorder_messages(test_tulu))

        merged_train = concatenate_datasets([train_alpaca, train_tulu, train_ultra])
        merged_test = concatenate_datasets([test_alpaca, test_tulu, test_ultra])

        merged_train.to_json("dataset/merged_train.jsonl", lines=True)
        merged_test.to_json("dataset/merged_test.json", lines=True)
    else:
        merged_train = load_dataset('json', data_files=train_path, split="train")
        merged_test = load_dataset('json', data_files=test_path, split="test")
    return merged_train, merged_test 